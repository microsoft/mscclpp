// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <mscclpp/ext/ep/moe_runtime.hpp>
#include <mscclpp/gpu_data_types.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../ep_quantization_reference.hpp"
#include "common/quantization.cuh"
#include "exception.hpp"
#include "mp_unit_tests.hpp"

namespace {

using Bf16 = typename mscclpp::bf16x2::ElementType;
using Fp8E4M3 = typename mscclpp::f8_e4m3x2::ElementType;

constexpr int NumRanks = 8;
constexpr int NumExperts = 16 * NumRanks;
constexpr int NumTopk = 8;
constexpr int CorrectnessTokens = 8;
constexpr int CorrectnessHidden = 4096;
// MXFP8 test values (index % 15) * 8 have at most four significant bits, so E4M3 represents them exactly.
// Tokens 16 apart, which reuse a dispatch staging slot with ten dispatch blocks, still get different values.
constexpr int Mxfp8ValueModulo = 15;
constexpr int PerfTokens = 32;
constexpr int PerfHidden = 7168;
constexpr int NumWarmups = 10;
constexpr int PairsPerGraph = 50;
constexpr int NumGraphReplays = 100;
constexpr int Threads = 256;

class CudaStream {
 public:
  CudaStream() { MSCCLPP_CUDATHROW(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
  ~CudaStream() {
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
  }

  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  operator cudaStream_t() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

class CudaGraph {
 public:
  ~CudaGraph() { reset(); }

  void reset() {
    if (exec_ != nullptr) cudaGraphExecDestroy(exec_);
    if (graph_ != nullptr) cudaGraphDestroy(graph_);
    exec_ = nullptr;
    graph_ = nullptr;
  }

  template <typename Operation>
  void capture(cudaStream_t stream, Operation operation) {
    MSCCLPP_CUDATHROW(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    operation();
    MSCCLPP_CUDATHROW(cudaStreamEndCapture(stream, &graph_));
    MSCCLPP_CUDATHROW(cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0));
  }

  void launch(cudaStream_t stream) const { MSCCLPP_CUDATHROW(cudaGraphLaunch(exec_, stream)); }

 private:
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t exec_ = nullptr;
};

struct TestBuffers {
  TestBuffers(int numTokens, int hidden, int numExperts = NumExperts)
      : input(static_cast<size_t>(numTokens) * hidden),
        fp8Input(static_cast<size_t>(numTokens) * hidden),
        output(static_cast<size_t>(numTokens) * hidden),
        expertOutput(static_cast<size_t>(numExperts) * numTokens * hidden),
        topkIdx(static_cast<size_t>(numTokens) * NumTopk),
        topkWeights(static_cast<size_t>(numTokens) * NumTopk),
        outputScales(static_cast<size_t>(numExperts) * numTokens * hidden / 128),
        srcInfo(static_cast<size_t>(numExperts) * numTokens),
        layoutRange(numExperts),
        outputCount(std::max(NumRanks, numExperts / NumRanks)) {}

  mscclpp::GpuBuffer<Bf16> input;
  mscclpp::GpuBuffer<Fp8E4M3> fp8Input;
  mscclpp::GpuBuffer<Bf16> output;
  mscclpp::GpuBuffer<Bf16> expertOutput;
  mscclpp::GpuBuffer<int64_t> topkIdx;
  mscclpp::GpuBuffer<float> topkWeights;
  mscclpp::GpuBuffer<float> outputScales;
  mscclpp::GpuBuffer<int> srcInfo;
  mscclpp::GpuBuffer<int64_t> layoutRange;
  mscclpp::GpuBuffer<int> outputCount;
};

std::array<int, NumTopk> routedExperts(int rank, int token, int numExperts) {
  std::vector<int> experts(numExperts);
  std::iota(experts.begin(), experts.end(), 0);
  std::seed_seq seed{42, rank, token};
  std::mt19937 random(seed);
  std::array<int, NumTopk> routes;
  std::sample(experts.begin(), experts.end(), routes.begin(), NumTopk, random);
  return routes;
}

MSCCLPP_HOST_DEVICE_INLINE float testTokenValue(int rank, int numTokens, int token, int valueModulo) {
  const int index = rank * numTokens + token;
  return static_cast<float>((valueModulo > 0 ? index % valueModulo : index) * NumTopk);
}

__global__ void initializeInputs(Bf16* input, float* topkWeights, int rank, int numTokens, int hidden,
                                 int valueModulo) {
  const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t inputElements = static_cast<size_t>(numTokens) * hidden;
  for (size_t index = thread; index < inputElements; index += stride) {
    const int token = static_cast<int>(index / hidden);
    input[index] = static_cast<Bf16>(testTokenValue(rank, numTokens, token, valueModulo));
  }

  const size_t routingElements = static_cast<size_t>(numTokens) * NumTopk;
  for (size_t index = thread; index < routingElements; index += stride) {
    topkWeights[index] = 1.0f / NumTopk;
  }
}

__global__ void quantizeStaticFp8Input(const mscclpp::bf16x8* input, mscclpp::f8_e4m3x8* output, int numVectors,
                                       float quantScale) {
  const int vectorIdx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (vectorIdx < numVectors) {
    output[vectorIdx] = mscclpp::ep::quantizeBf16x8ToStaticFp8(input[vectorIdx], quantScale);
  }
}

MSCCLPP_DEVICE_INLINE float fp8ToFloat(Fp8E4M3 value) {
  mscclpp::f8_e4m3x2 packed;
  packed.data[0] = value;
  packed.data[1] = value;
  return mscclpp::to<mscclpp::f32x2>(packed).data[0];
}

__global__ void initializeThroughputFp8(Fp8E4M3* input, float* scales, const Bf16* reference, int numTokens,
                                        int hidden) {
  const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t elements = static_cast<size_t>(numTokens) * hidden;
  mscclpp::f32x2 value;
  value.data[0] = 1.0f;
  value.data[1] = 1.0f;
  const auto one = mscclpp::to<mscclpp::f8_e4m3x2>(value).data[0];
  for (size_t index = thread; index < elements; index += stride) input[index] = one;
  const int scalesPerRow = hidden / 128;
  for (size_t index = thread; index < static_cast<size_t>(numTokens) * scalesPerRow; index += stride) {
    scales[index] = static_cast<float>(reference[index * 128]);
  }
}

__global__ void stageThroughputFp8ExpertOutput(Bf16* output, const Fp8E4M3* input, const float* scales,
                                               const float* rowWeights, int rows, int hidden) {
  const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index = thread; index < static_cast<size_t>(rows) * hidden; index += stride) {
    const int row = static_cast<int>(index / hidden);
    const float weight = rowWeights[row];
    output[index] =
        weight == 0.0f
            ? static_cast<Bf16>(0.0f)
            : static_cast<Bf16>(fp8ToFloat(input[index]) *
                                scales[static_cast<size_t>(row) * (hidden / 128) + index % hidden / 128] * weight);
  }
}

__global__ void initializeThroughputMxfp8(Fp8E4M3* input, uint8_t* scales, const Bf16* reference, int numTokens,
                                          int hidden) {
  const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index = thread; index < static_cast<size_t>(numTokens) * hidden; index += stride) {
    const float value = static_cast<float>(reference[index]);
    const uint8_t scale = mscclpp::ep::quantizeE8M0Scale(std::abs(value));
    mscclpp::f32x2 scaled;
    scaled.data[0] = scaled.data[1] = value * mscclpp::ep::inverseE8M0Scale(scale);
    input[index] = mscclpp::to<mscclpp::f8_e4m3x2>(scaled).data[0];
    if (index % 32 == 0) scales[index / 32] = scale;
  }
}

__global__ void stageThroughputMxfp8ExpertOutput(Bf16* output, const Fp8E4M3* input, const uint8_t* scales,
                                                 const float* rowWeights, int rows, int hidden) {
  const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t index = thread; index < static_cast<size_t>(rows) * hidden; index += stride) {
    const float weight = rowWeights[index / hidden];
    output[index] = static_cast<Bf16>(
        weight == 0.0f ? 0.0f : std::ldexp(fp8ToFloat(input[index]), int{scales[index / 32]} - 127) * weight);
  }
}

__global__ void dequantizeExpertMajor(Bf16* output, const Fp8E4M3* input, const float* scales, int rowsPerExpert,
                                      int numLocalExperts, int hidden) {
  const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t elements = static_cast<size_t>(numLocalExperts) * rowsPerExpert * hidden;
  for (size_t index = thread; index < elements; index += stride) {
    const int row = static_cast<int>(index / hidden);
    const int hiddenIndex = static_cast<int>(index % hidden);
    const size_t scaleIndex =
        (static_cast<size_t>(row / rowsPerExpert) * (hidden / 128) + hiddenIndex / 128) * rowsPerExpert +
        row % rowsPerExpert;
    const float scale = scales[scaleIndex];
    output[index] = static_cast<Bf16>(fp8ToFloat(input[index]) * scale);
  }
}

__global__ void stageRankMajorExpertOutput(Bf16* output, const void* input, const uint8_t* scales, const int* topkIdx,
                                           const float* topkWeights, int rank, int rows, int hidden, bool directSend,
                                           int numExperts) {
  const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t elements = static_cast<size_t>(rows) * hidden * (directSend ? static_cast<size_t>(NumTopk) : size_t{1});
  for (size_t index = thread; index < elements; index += stride) {
    const int hiddenIndex = static_cast<int>(index % hidden);
    const size_t routeIndex = index / hidden;
    const int topkLane = directSend ? static_cast<int>(routeIndex % NumTopk) : 0;
    const int row = static_cast<int>(directSend ? routeIndex / NumTopk : routeIndex);
    float localWeight = 0.0f;
    if (directSend) {
      const int expert = topkIdx[static_cast<size_t>(row) * NumTopk + topkLane];
      if (expert >= 0 && expert < numExperts && expert / (numExperts / NumRanks) == rank) {
        localWeight = 1.0f;
      }
    } else {
      for (int lane = 0; lane < NumTopk; ++lane) {
        const int expert = topkIdx[static_cast<size_t>(row) * NumTopk + lane];
        if (expert >= 0 && expert < numExperts && expert / (numExperts / NumRanks) == rank) {
          localWeight += topkWeights[static_cast<size_t>(row) * NumTopk + lane];
        }
      }
    }
    const size_t elementIndex = static_cast<size_t>(row) * hidden + hiddenIndex;
    const float value =
        scales == nullptr
            ? static_cast<float>(static_cast<const Bf16*>(input)[elementIndex])
            : fp8ToFloat(static_cast<const Fp8E4M3*>(input)[elementIndex]) *
                  ldexpf(1.0f,
                         static_cast<int>(scales[static_cast<size_t>(row) * (hidden / 32) + hiddenIndex / 32]) - 127);
    output[index] = localWeight == 0.0f ? static_cast<Bf16>(0.0f) : static_cast<Bf16>(value * localWeight);
  }
}

__global__ void stageStaticFp8RankMajorExpertOutput(void* output, const Fp8E4M3* input, const int* topkIdx,
                                                    const float* topkWeights, int rank, int rows, int hidden,
                                                    bool directSend, int numExperts, float dispatchScale,
                                                    bool fp8Output, float combineScale) {
  const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t elements = static_cast<size_t>(rows) * hidden * (directSend ? static_cast<size_t>(NumTopk) : size_t{1});
  for (size_t index = thread; index < elements; index += stride) {
    const int hiddenIndex = static_cast<int>(index % hidden);
    const size_t routeIndex = index / hidden;
    const int topkLane = directSend ? static_cast<int>(routeIndex % NumTopk) : 0;
    const int row = static_cast<int>(directSend ? routeIndex / NumTopk : routeIndex);
    float localWeight = 0.0f;
    if (directSend) {
      const int expert = topkIdx[static_cast<size_t>(row) * NumTopk + topkLane];
      if (expert >= 0 && expert < numExperts && expert / (numExperts / NumRanks) == rank) {
        localWeight = 1.0f;
      }
    } else {
      for (int lane = 0; lane < NumTopk; ++lane) {
        const int expert = topkIdx[static_cast<size_t>(row) * NumTopk + lane];
        if (expert >= 0 && expert < numExperts && expert / (numExperts / NumRanks) == rank) {
          localWeight += topkWeights[static_cast<size_t>(row) * NumTopk + lane];
        }
      }
    }
    const float weighted = localWeight == 0.0f ? 0.0f
                                               : fp8ToFloat(input[static_cast<size_t>(row) * hidden + hiddenIndex]) *
                                                     (localWeight / dispatchScale);
    if (fp8Output) {
      mscclpp::f32x2 scaled;
      scaled.data[0] = weighted * combineScale;
      scaled.data[1] = scaled.data[0];
      static_cast<Fp8E4M3*>(output)[index] = mscclpp::to<mscclpp::f8_e4m3x2>(scaled).data[0];
    } else {
      static_cast<Bf16*>(output)[index] = static_cast<Bf16>(weighted);
    }
  }
}

__global__ void stageThroughputExpertOutput(Bf16* output, const Bf16* input, const float* rowWeights, int rows,
                                            int hidden) {
  const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t elements = static_cast<size_t>(rows) * hidden;
  for (size_t index = thread; index < elements; index += stride) {
    const int row = static_cast<int>(index / hidden);
    const float weight = rowWeights[row];
    output[index] =
        weight == 0.0f ? static_cast<Bf16>(0.0f) : static_cast<Bf16>(static_cast<float>(input[index]) * weight);
  }
}

// CUDA rejects empty grids, so keep one block for ranks without input tokens.
int numBlocks(size_t elements) {
  return static_cast<int>(std::clamp<size_t>((elements + Threads - 1) / Threads, 1, 4096));
}

void initializeTestBuffers(TestBuffers& buffers, int rank, int numTokens, int hidden, cudaStream_t stream,
                           int numExperts = NumExperts, int valueModulo = 0) {
  std::vector<int64_t> topkIdx(static_cast<size_t>(numTokens) * NumTopk);
  for (int token = 0; token < numTokens; ++token) {
    const auto experts = routedExperts(rank, token, numExperts);
    std::copy(experts.begin(), experts.end(), topkIdx.begin() + static_cast<size_t>(token) * NumTopk);
  }
  MSCCLPP_CUDATHROW(cudaMemcpyAsync(buffers.topkIdx.data(), topkIdx.data(), topkIdx.size() * sizeof(int64_t),
                                    cudaMemcpyHostToDevice, stream));
  const size_t elements = std::max(static_cast<size_t>(numTokens) * hidden, static_cast<size_t>(numTokens) * NumTopk);
  initializeInputs<<<numBlocks(elements), Threads, 0, stream>>>(buffers.input.data(), buffers.topkWeights.data(), rank,
                                                                numTokens, hidden, valueModulo);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  MSCCLPP_CUDATHROW(cudaMemsetAsync(buffers.output.data(), 0, buffers.output.bytes(), stream));
  MSCCLPP_CUDATHROW(cudaMemsetAsync(buffers.expertOutput.data(), 0, buffers.expertOutput.bytes(), stream));
  MSCCLPP_CUDATHROW(cudaMemsetAsync(buffers.outputScales.data(), 0, buffers.outputScales.bytes(), stream));
  MSCCLPP_CUDATHROW(cudaMemsetAsync(buffers.srcInfo.data(), 0, buffers.srcInfo.bytes(), stream));
  MSCCLPP_CUDATHROW(cudaMemsetAsync(buffers.layoutRange.data(), 0, buffers.layoutRange.bytes(), stream));
  MSCCLPP_CUDATHROW(cudaMemsetAsync(buffers.outputCount.data(), 0, buffers.outputCount.bytes(), stream));
  // Finish the host routing copy before its source vector is destroyed.
  MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
}

std::string caseName(mscclpp::ep::DispatchLayout layout, mscclpp::ep::CombineMode combineMode,
                     mscclpp::ep::DispatchDataType dataType) {
  const char* layoutName = layout == mscclpp::ep::DispatchLayout::EXPERT_MAJOR ? "expert-major" : "rank-major";
  const char* combineName =
      combineMode == mscclpp::ep::CombineMode::RANK_LOCAL_REDUCE ? "rank-local-reduce" : "direct-send";
  const char* dataTypeName = dataType == mscclpp::ep::DispatchDataType::BF16              ? "bf16"
                             : dataType == mscclpp::ep::DispatchDataType::FP8_E4M3        ? "fp8-e4m3"
                             : dataType == mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC ? "fp8-e4m3-static"
                                                                                          : "mxfp8-e4m3";
  return std::string(layoutName) + "/" + combineName + "/" + dataTypeName;
}

struct OutputExpectation {
  float expected;
  double highPrecision;
};

std::vector<OutputExpectation> makeOutputExpectation(int rank, int numTokens, int valueModulo,
                                                     mscclpp::ep::DispatchLayout layout,
                                                     mscclpp::ep::CombineMode combineMode,
                                                     mscclpp::ep::QuantConfig quant = {},
                                                     mscclpp::ep::MoEMode runtimeMode = mscclpp::ep::MoEMode::LATENCY) {
  using namespace mscclpp::ep;
  using mscclpp::test::referenceFp8E4M3;
  using mscclpp::test::referenceFp8E4M3Value;
  const bool directSend = runtimeMode == MoEMode::LATENCY && combineMode == CombineMode::DIRECT_SEND;
  const bool expertMajor = layout == DispatchLayout::EXPERT_MAJOR;
  const bool staticFp8 = quant.dispatchDataType == DispatchDataType::FP8_E4M3_STATIC;
  const bool fp8Combine = quant.combineDataType == DispatchDataType::FP8_E4M3_STATIC;
  const float dispatchScale = quant.scale.first;
  const float combineScale = quant.scale.second.value_or(dispatchScale);
  constexpr float Weight = 1.0f / NumTopk;
  std::vector<OutputExpectation> expectation;
  expectation.reserve(numTokens);
  for (int token = 0; token < numTokens; ++token) {
    const float input = testTokenValue(rank, numTokens, token, valueModulo);
    float dispatched = static_cast<float>(static_cast<Bf16>(input));
    // Each synthetic token is constant across hidden, so every scale block has the same maximum.
    switch (quant.dispatchDataType) {
      case DispatchDataType::BF16:
        break;
      case DispatchDataType::FP8_E4M3:
        if (runtimeMode == MoEMode::LATENCY) {
          const float maximum = std::max(std::abs(dispatched), 1e-4f);
          const float encoded =
              static_cast<float>(referenceFp8E4M3Value(referenceFp8E4M3(dispatched * (448.0f / maximum))));
          dispatched = static_cast<float>(static_cast<Bf16>(encoded * (maximum / 448.0f)));
        }
        // Throughput inputs are prequantized as E4M3(1) with the BF16 input value as their scale.
        break;
      case DispatchDataType::MXFP8_E4M3: {
        const int scale = mscclpp::test::referenceScale(std::abs(dispatched)) - 127;
        const float encoded =
            static_cast<float>(referenceFp8E4M3Value(referenceFp8E4M3(dispatched * std::ldexp(1.0f, -scale))));
        dispatched = encoded * std::ldexp(1.0f, scale);
        break;
      }
      case DispatchDataType::FP8_E4M3_STATIC:
        dispatched = static_cast<float>(referenceFp8E4M3Value(referenceFp8E4M3(dispatched * dispatchScale)));
        break;
    }
    const auto experts = routedExperts(rank, token, NumExperts);
    std::array<int, NumRanks> counts{};
    for (int expert : experts) ++counts[expert / (NumExperts / NumRanks)];
    std::array<bool, NumRanks> visited{};
    float accumulated = 0.0f;
    double highPrecision = 0.0;
    for (int expert : experts) {
      highPrecision += static_cast<double>(input) / NumTopk;
      const int destination = expert / (NumExperts / NumRanks);
      if (!directSend && visited[destination]) continue;
      visited[destination] = true;
      const float localWeight = directSend ? 1.0f : counts[destination] * Weight;
      float weighted = staticFp8 ? dispatched * (localWeight / dispatchScale) : dispatched * localWeight;
      if (expertMajor && !directSend) {
        weighted = 0.0f;
        for (int localExpert = 0; localExpert < counts[destination]; ++localExpert) {
          weighted = std::fma(dispatched, Weight, weighted);
        }
      }
      const float partial = fp8Combine
                                ? static_cast<float>(referenceFp8E4M3Value(referenceFp8E4M3(weighted * combineScale)))
                                : static_cast<float>(static_cast<Bf16>(weighted));
      const float accumulationScale = (fp8Combine ? 1.0f / combineScale : 1.0f) * (directSend ? Weight : 1.0f);
      accumulated = std::fma(partial, accumulationScale, accumulated);
    }
    expectation.push_back({static_cast<float>(static_cast<Bf16>(accumulated)), highPrecision});
  }
  return expectation;
}

std::string checkOutput(const Bf16* output, const std::vector<OutputExpectation>& expectation, int hidden) {
  const int numTokens = static_cast<int>(expectation.size());
  std::vector<Bf16> hostOutput(static_cast<size_t>(numTokens) * hidden);
  MSCCLPP_CUDATHROW(cudaMemcpy(hostOutput.data(), output, hostOutput.size() * sizeof(Bf16), cudaMemcpyDeviceToHost));
  for (int token = 0; token < numTokens; ++token) {
    const float expected = expectation[token].expected;
    for (int hiddenIndex = 0; hiddenIndex < hidden; ++hiddenIndex) {
      const float actual = static_cast<float>(hostOutput[static_cast<size_t>(token) * hidden + hiddenIndex]);
      if (!std::isfinite(actual) || actual != expected) {
        std::ostringstream error;
        error << "mismatch at token " << token << ", hidden " << hiddenIndex << ": expected " << expected << ", got "
              << actual;
        return error.str();
      }
    }
  }
  return {};
}

void reportPrecisionLoss(const std::vector<OutputExpectation>& expectation, int rank, const std::string& label) {
  std::array<double, 2> localErrors{};
  for (const auto& value : expectation) {
    const double absoluteError = std::abs(static_cast<double>(value.expected) - value.highPrecision);
    localErrors[0] = std::max(localErrors[0], absoluteError);
    if (value.highPrecision != 0.0) {
      localErrors[1] = std::max(localErrors[1], absoluteError / std::abs(value.highPrecision));
    }
  }
  std::array<double, 2> globalErrors{};
  MPI_Reduce(localErrors.data(), globalErrors.data(), static_cast<int>(localErrors.size()), MPI_DOUBLE, MPI_MAX, 0,
             MPI_COMM_WORLD);
  if (rank == 0) {
    std::cout << "[ PRECISION ] " << label << ": max_abs_error=" << globalErrors[0]
              << ", max_rel_error=" << globalErrors[1] << " (vs high precision)" << std::endl;
  }
}

std::string checkCounts(const int* outputCount, mscclpp::ep::DispatchLayout layout,
                        const std::array<int, NumRanks>& numTokensPerRank, int rank, int numExperts) {
  const bool expertMajor = layout == mscclpp::ep::DispatchLayout::EXPERT_MAJOR;
  const int numLocalExperts = numExperts / NumRanks;
  const int countSize = expertMajor ? numLocalExperts : NumRanks;
  std::vector<int> hostCount(countSize);
  MSCCLPP_CUDATHROW(cudaMemcpy(hostCount.data(), outputCount, hostCount.size() * sizeof(int), cudaMemcpyDeviceToHost));
  std::vector<int> expected(countSize, 0);
  for (int source = 0; source < NumRanks; ++source) {
    for (int token = 0; token < numTokensPerRank[source]; ++token) {
      bool received = false;
      for (int expert : routedExperts(source, token, numExperts)) {
        if (expert / numLocalExperts == rank) {
          if (expertMajor) ++expected[expert % numLocalExperts];
          received = true;
        }
      }
      if (!expertMajor && received) ++expected[source];
    }
  }
  for (int index = 0; index < countSize; ++index) {
    if (hostCount[index] != expected[index]) {
      std::ostringstream error;
      error << "output count " << index << ": expected " << expected[index] << ", got " << hostCount[index];
      return error.str();
    }
  }
  return {};
}

void assertCollectiveSuccess(const std::string& localError, const std::string& label) {
  const int localSuccess = localError.empty() ? 1 : 0;
  int globalSuccess = 0;
  MPI_Allreduce(&localSuccess, &globalSuccess, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (globalSuccess == 0) {
    FAIL() << label << ": " << (localError.empty() ? "failed on another rank" : localError);
  }
}

struct ThroughputExpectation {
  std::vector<float> rowWeights;
  std::vector<int> outputCount;
  int numRecvTokens = 0;
  int totalRows = 0;
};

ThroughputExpectation makeThroughputExpectation(mscclpp::ep::DispatchLayout layout, int rank,
                                                const std::array<int, NumRanks>& numTokensPerRank, int maxTokensPerRank,
                                                int numExperts) {
  const int numLocalExperts = numExperts / NumRanks;
  ThroughputExpectation expectation;
  if (layout == mscclpp::ep::DispatchLayout::TOKEN_MAJOR) {
    expectation.outputCount.assign(numLocalExperts, 0);
    expectation.rowWeights.reserve(static_cast<size_t>(NumRanks) * maxTokensPerRank);
  } else {
    expectation.outputCount.assign(NumRanks, 0);
    expectation.rowWeights.assign(static_cast<size_t>(NumRanks) * maxTokensPerRank, 0.0f);
  }

  std::vector<int> rankOffsets(NumRanks, 0);
  for (int source = 0; source < NumRanks; ++source) {
    for (int token = 0; token < numTokensPerRank[source]; ++token) {
      float localWeight = 0.0f;
      for (int expert : routedExperts(source, token, numExperts)) {
        if (expert >= 0 && expert < numExperts && expert / numLocalExperts == rank) {
          localWeight += 1.0f / NumTopk;
          if (layout == mscclpp::ep::DispatchLayout::TOKEN_MAJOR) {
            ++expectation.outputCount[expert % numLocalExperts];
          }
        }
      }
      if (localWeight == 0.0f) continue;
      if (layout == mscclpp::ep::DispatchLayout::TOKEN_MAJOR) {
        expectation.rowWeights.push_back(localWeight);
      } else {
        expectation.rowWeights[static_cast<size_t>(source) * maxTokensPerRank + rankOffsets[source]] = localWeight;
        ++expectation.outputCount[source];
        ++rankOffsets[source];
      }
      ++expectation.numRecvTokens;
    }
  }
  expectation.totalRows = layout == mscclpp::ep::DispatchLayout::TOKEN_MAJOR
                              ? expectation.numRecvTokens
                              : static_cast<int>(expectation.rowWeights.size());
  return expectation;
}

std::string checkThroughputCounts(const int* outputCount, const ThroughputExpectation& expectation) {
  std::vector<int> hostCount(expectation.outputCount.size());
  MSCCLPP_CUDATHROW(cudaMemcpy(hostCount.data(), outputCount, hostCount.size() * sizeof(int), cudaMemcpyDeviceToHost));
  for (size_t index = 0; index < hostCount.size(); ++index) {
    if (hostCount[index] != expectation.outputCount[index]) {
      std::ostringstream error;
      error << "throughput output count " << index << ": expected " << expectation.outputCount[index] << ", got "
            << hostCount[index];
      return error.str();
    }
  }
  return {};
}

std::unique_ptr<mscclpp::ep::MoERuntime> createRuntime(mscclpp::Communicator& communicator, int numTokens, int hidden,
                                                       mscclpp::ep::DispatchLayout layout,
                                                       mscclpp::ep::CombineMode combineMode,
                                                       int numExperts = NumExperts) {
  return std::make_unique<mscclpp::ep::MoERuntime>(communicator, mscclpp::ep::MoEMode::LATENCY, numTokens, hidden,
                                                   numExperts, NumTopk, layout, combineMode);
}

std::unique_ptr<mscclpp::ep::MoERuntime> createThroughputRuntime(mscclpp::Communicator& communicator, int numTokens,
                                                                 int hidden, mscclpp::ep::DispatchLayout layout,
                                                                 int numExperts = NumExperts) {
  return std::make_unique<mscclpp::ep::MoERuntime>(communicator, mscclpp::ep::MoEMode::THROUGHPUT, numTokens, hidden,
                                                   numExperts, NumTopk, layout);
}

std::array<int, NumRanks> uniformTokens(int numTokens) {
  std::array<int, NumRanks> numTokensPerRank;
  numTokensPerRank.fill(numTokens);
  return numTokensPerRank;
}

void runCorrectnessCase(
    mscclpp::Communicator& communicator, int rank, int dispatchBlocks, int combineBlocks,
    mscclpp::ep::DispatchLayout layout, mscclpp::ep::CombineMode combineMode, mscclpp::ep::DispatchDataType dataType,
    int hidden = CorrectnessHidden,
    const std::array<int, NumRanks>& numTokensPerRank = uniformTokens(CorrectnessTokens),
    mscclpp::ep::QuantConfig::InputMode inputMode = mscclpp::ep::QuantConfig::InputMode::PREQUANTIZED,
    mscclpp::ep::DispatchDataType combineDataType = mscclpp::ep::DispatchDataType::BF16,
    std::optional<float> combineScale = std::nullopt) {
  const int numTokens = numTokensPerRank[rank];
  // Every rank must use the same active capacity, so take it from the shared token counts.
  const int maxTokensPerRank = *std::max_element(numTokensPerRank.begin(), numTokensPerRank.end());
  const std::string label =
      caseName(layout, combineMode, dataType) + "/hidden=" + std::to_string(hidden) +
      "/dispatch_blocks=" + std::to_string(dispatchBlocks) + "/tokens=" + std::to_string(numTokens) +
      (combineDataType == mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC ? "/combine=fp8-static" : "");
  auto runtime = createRuntime(communicator, maxTokensPerRank, hidden, layout, combineMode);
  ASSERT_TRUE(runtime->isAvailable());
  runtime->initialize();

  const bool expertMajor = layout == mscclpp::ep::DispatchLayout::EXPERT_MAJOR;
  const bool blockFp8 = dataType == mscclpp::ep::DispatchDataType::FP8_E4M3;
  const bool staticFp8 = dataType == mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC;
  const bool mxfp8 = dataType == mscclpp::ep::DispatchDataType::MXFP8_E4M3;
  const bool fp8Combine = combineDataType == mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC;
  ASSERT_FALSE(expertMajor && mxfp8);
  const int valueModulo = mxfp8 || staticFp8 ? Mxfp8ValueModulo : 0;

  CudaStream stream;
  // Size buffers by capacity so a rank without tokens still passes valid pointers.
  TestBuffers buffers(maxTokensPerRank, hidden);
  initializeTestBuffers(buffers, rank, numTokens, hidden, stream, NumExperts, valueModulo);
  constexpr float StaticFp8Scale = 0.5f;
  const mscclpp::ep::QuantConfig quant{
      .dispatchDataType = dataType,
      .scale = {staticFp8 ? StaticFp8Scale : 1.0f, combineScale},
      .inputMode = inputMode,
      .combineDataType = combineDataType,
  };
  const void* dispatchInput = buffers.input.data();
  if (staticFp8 && inputMode == mscclpp::ep::QuantConfig::InputMode::PREQUANTIZED) {
    const int numVectors = numTokens * hidden / mscclpp::bf16x8::Size;
    quantizeStaticFp8Input<<<numBlocks(numVectors), Threads, 0, stream>>>(
        reinterpret_cast<const mscclpp::bf16x8*>(buffers.input.data()),
        reinterpret_cast<mscclpp::f8_e4m3x8*>(buffers.fp8Input.data()), numVectors, StaticFp8Scale);
    MSCCLPP_CUDATHROW(cudaGetLastError());
    dispatchInput = buffers.fp8Input.data();
  }

  void* dispatchOutput = runtime->dispatchOutputBuffer();
  void* outputScales = expertMajor && blockFp8 ? static_cast<void*>(buffers.outputScales.data())
                                               : (mxfp8 ? runtime->outputScalesBuffer() : nullptr);
  auto* outputTopkIdx = expertMajor ? nullptr : static_cast<int*>(runtime->outputTopkIdsBuffer());
  auto* outputTopkWeights = expertMajor ? nullptr : static_cast<float*>(runtime->outputTopkWeightsBuffer());
  const auto handle = runtime->dispatch(mscclpp::ep::DispatchRequest{mscclpp::ep::LatencyDispatchRequest{
      .output = dispatchOutput,
      .outputScales = outputScales,
      .outputSrcInfo = expertMajor ? buffers.srcInfo.data() : nullptr,
      .outputTopkIdx = outputTopkIdx,
      .outputTopkWeights = outputTopkWeights,
      .outputLayoutRange = expertMajor ? buffers.layoutRange.data() : nullptr,
      .outputCount = buffers.outputCount.data(),
      .input = dispatchInput,
      .topkIdx = buffers.topkIdx.data(),
      .topkWeights = buffers.topkWeights.data(),
      .numTokens = numTokens,
      .maxTokensPerRank = maxTokensPerRank,
      .invalidTokenExpertId = NumExperts,
      .quant = quant,
      .numBlocks = dispatchBlocks,
      .stream = stream,
  }});

  const void* expertOutput = dispatchOutput;
  if (blockFp8 && expertMajor) {
    const int rows = NumRanks * maxTokensPerRank;
    const int numLocalExperts = NumExperts / NumRanks;
    const size_t elements = static_cast<size_t>(numLocalExperts) * rows * hidden;
    dequantizeExpertMajor<<<numBlocks(elements), Threads, 0, stream>>>(
        buffers.expertOutput.data(), static_cast<const Fp8E4M3*>(dispatchOutput), buffers.outputScales.data(), rows,
        numLocalExperts, hidden);
    MSCCLPP_CUDATHROW(cudaGetLastError());
    expertOutput = buffers.expertOutput.data();
  } else if (staticFp8) {
    void* combineInput = runtime->combineInputBuffer();
    const bool directSend = combineMode == mscclpp::ep::CombineMode::DIRECT_SEND;
    const int rows = NumRanks * maxTokensPerRank;
    const size_t elements = static_cast<size_t>(rows) * hidden * (directSend ? NumTopk : 1);
    stageStaticFp8RankMajorExpertOutput<<<numBlocks(elements), Threads, 0, stream>>>(
        combineInput, static_cast<const Fp8E4M3*>(dispatchOutput), outputTopkIdx, outputTopkWeights, rank, rows, hidden,
        directSend, NumExperts, StaticFp8Scale, fp8Combine, quant.scale.second.value_or(quant.scale.first));
    MSCCLPP_CUDATHROW(cudaGetLastError());
    expertOutput = combineInput;
  } else if (!expertMajor) {
    auto* combineInput = static_cast<Bf16*>(runtime->combineInputBuffer());
    const bool directSend = combineMode == mscclpp::ep::CombineMode::DIRECT_SEND;
    const int rows = NumRanks * maxTokensPerRank;
    const size_t elements = static_cast<size_t>(rows) * hidden * (directSend ? NumTopk : 1);
    stageRankMajorExpertOutput<<<numBlocks(elements), Threads, 0, stream>>>(
        combineInput, dispatchOutput, static_cast<const uint8_t*>(outputScales), outputTopkIdx, outputTopkWeights, rank,
        rows, hidden, directSend, NumExperts);
    MSCCLPP_CUDATHROW(cudaGetLastError());
    expertOutput = combineInput;
  }

  runtime->combine(mscclpp::ep::CombineRequest{mscclpp::ep::LatencyCombineRequest{
      .output = buffers.output.data(),
      .input = expertOutput,
      .handle = handle,
      .numBlocks = combineBlocks,
      .stream = stream,
  }});
  MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));

  std::string error = checkCounts(buffers.outputCount.data(), layout, numTokensPerRank, rank, NumExperts);
  const auto expectation = makeOutputExpectation(rank, numTokens, valueModulo, layout, combineMode, quant);
  if (error.empty()) {
    error = checkOutput(buffers.output.data(), expectation, hidden);
  }
  assertCollectiveSuccess(error, label);
  reportPrecisionLoss(expectation, rank, label);

  runtime.reset();
  communicator.bootstrap()->barrier();
}

struct ThroughputTestCase {
  bool usePreparation = false;
  int numTokens = CorrectnessTokens;
  int hidden = CorrectnessHidden;
  int runtimeCapacity = CorrectnessTokens;
  mscclpp::ep::DispatchDataType dataType = mscclpp::ep::DispatchDataType::BF16;
  bool varyTokensByRank = false;
};

void runThroughputCorrectnessCase(mscclpp::Communicator& communicator, int rank, int dispatchBlocks, int combineBlocks,
                                  mscclpp::ep::DispatchLayout layout, ThroughputTestCase testCase = {}) {
  const bool prepared = testCase.usePreparation;
  const int maxTokensPerRank = testCase.numTokens;
  std::array<int, NumRanks> numTokensPerRank;
  for (int source = 0; source < NumRanks; ++source) {
    numTokensPerRank[source] = testCase.varyTokensByRank ? source + 1 : testCase.numTokens;
  }
  const int numTokens = numTokensPerRank[rank];
  const int hidden = testCase.hidden;
  const bool mxfp8 = testCase.dataType == mscclpp::ep::DispatchDataType::MXFP8_E4M3;
  const bool useFp8 = mxfp8 || testCase.dataType == mscclpp::ep::DispatchDataType::FP8_E4M3;
  const int numScales = useFp8 ? hidden / (mxfp8 ? 32 : 128) : 0;
  // Keep larger synthetic inputs exactly representable after BF16 expert weighting.
  const int valueModulo = mxfp8 ? Mxfp8ValueModulo : numTokens > CorrectnessTokens ? 32 : 0;
  const char* layoutName = layout == mscclpp::ep::DispatchLayout::TOKEN_MAJOR ? "token-major" : "rank-major";
  const std::string label = std::string("throughput/") + layoutName +
                            (mxfp8    ? "/mxfp8"
                             : useFp8 ? "/fp8-e4m3"
                                      : "/bf16");
  auto runtime = createThroughputRuntime(communicator, testCase.runtimeCapacity, hidden, layout);
  ASSERT_TRUE(runtime->isAvailable());
  runtime->initialize();

  CudaStream stream;
  TestBuffers buffers(numTokens, hidden);
  initializeTestBuffers(buffers, rank, numTokens, hidden, stream, NumExperts, valueModulo);
  mscclpp::GpuBuffer<Fp8E4M3> fp8Input(useFp8 ? static_cast<size_t>(numTokens) * hidden : 1);
  mscclpp::GpuBuffer<float> inputScales(useFp8 ? static_cast<size_t>(numTokens) * numScales : 1);
  mscclpp::GpuBuffer<uint8_t> mxfp8Scales(mxfp8 ? static_cast<size_t>(numTokens) * numScales : 1);
  if (mxfp8) {
    initializeThroughputMxfp8<<<numBlocks(static_cast<size_t>(numTokens) * hidden), Threads, 0, stream>>>(
        fp8Input.data(), mxfp8Scales.data(), buffers.input.data(), numTokens, hidden);
    MSCCLPP_CUDATHROW(cudaGetLastError());
  } else if (useFp8) {
    initializeThroughputFp8<<<numBlocks(static_cast<size_t>(numTokens) * hidden), Threads, 0, stream>>>(
        fp8Input.data(), inputScales.data(), buffers.input.data(), numTokens, hidden);
    MSCCLPP_CUDATHROW(cudaGetLastError());
  }
  const void* input = useFp8 ? static_cast<const void*>(fp8Input.data()) : buffers.input.data();

  const ThroughputExpectation expectation =
      makeThroughputExpectation(layout, rank, numTokensPerRank, maxTokensPerRank, NumExperts);
  mscclpp::GpuBuffer<float> rowWeights(expectation.totalRows > 0 ? static_cast<size_t>(expectation.totalRows) : 1);
  if (expectation.totalRows > 0) {
    MSCCLPP_CUDATHROW(cudaMemcpyAsync(rowWeights.data(), expectation.rowWeights.data(),
                                      sizeof(float) * static_cast<size_t>(expectation.totalRows),
                                      cudaMemcpyHostToDevice, stream));
  }

  const size_t elements = static_cast<size_t>(expectation.totalRows) * hidden;
  const size_t metadataElements = static_cast<size_t>(expectation.totalRows) * NumTopk;
  auto* receivedTopkIdx = static_cast<int*>(runtime->outputTopkIdsBuffer());
  auto* receivedTopkWeights = static_cast<float*>(runtime->outputTopkWeightsBuffer());
  auto* receivedScales = static_cast<float*>(runtime->outputScalesBuffer());
  void* dispatchOutput = runtime->dispatchOutputBuffer();
  auto* combineInput = static_cast<Bf16*>(runtime->combineInputBuffer());
  mscclpp::ep::PrepareHandle preparation;
  auto prepare = [&] {
    return runtime->prepare({.topkIdx = buffers.topkIdx.data(),
                             .numTokens = numTokens,
                             .maxTokensPerRank = maxTokensPerRank,
                             .numBlocks = dispatchBlocks,
                             .stream = stream,
                             .outputCount = buffers.outputCount.data()});
  };
  if (prepared) preparation = prepare();

  mscclpp::ep::ThroughputDispatchRequest request{
      .input = input,
      .inputScales = mxfp8    ? static_cast<const void*>(mxfp8Scales.data())
                     : useFp8 ? inputScales.data()
                              : nullptr,
      .topkIdx = buffers.topkIdx.data(),
      .topkWeights = buffers.topkWeights.data(),
      .numTokens = numTokens,
      .maxTokensPerRank = maxTokensPerRank,
      .dispatchDataType = testCase.dataType,
      .numBlocks = dispatchBlocks,
      .stream = stream,
      .prepareHandle = preparation,
  };
  auto operation = [&] {
    request.prepareHandle = preparation;
    const auto handle = runtime->dispatch(mscclpp::ep::DispatchRequest{request});

    if (expectation.totalRows > 0) {
      if (mxfp8) {
        stageThroughputMxfp8ExpertOutput<<<numBlocks(elements), Threads, 0, stream>>>(
            combineInput, static_cast<const Fp8E4M3*>(dispatchOutput),
            static_cast<const uint8_t*>(runtime->outputScalesBuffer()), rowWeights.data(), expectation.totalRows,
            hidden);
      } else if (useFp8) {
        stageThroughputFp8ExpertOutput<<<numBlocks(elements), Threads, 0, stream>>>(
            combineInput, static_cast<const Fp8E4M3*>(dispatchOutput), receivedScales, rowWeights.data(),
            expectation.totalRows, hidden);
      } else {
        stageThroughputExpertOutput<<<numBlocks(elements), Threads, 0, stream>>>(
            combineInput, static_cast<const Bf16*>(dispatchOutput), rowWeights.data(), expectation.totalRows, hidden);
      }
      MSCCLPP_CUDATHROW(cudaGetLastError());
    }

    runtime->combine(mscclpp::ep::CombineRequest{mscclpp::ep::ThroughputCombineRequest{
        .output = buffers.output.data(),
        .handle = handle,
        .numBlocks = combineBlocks,
        .stream = stream,
    }});
  };
  operation();
  if (prepared) operation();
  MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));

  std::string error = prepared ? checkThroughputCounts(buffers.outputCount.data(), expectation) : "";
  const auto outputExpectation =
      makeOutputExpectation(rank, numTokens, valueModulo, layout, mscclpp::ep::CombineMode::RANK_LOCAL_REDUCE,
                            {.dispatchDataType = testCase.dataType}, mscclpp::ep::MoEMode::THROUGHPUT);
  if (error.empty()) {
    error = checkOutput(buffers.output.data(), outputExpectation, hidden);
  }
  assertCollectiveSuccess(error, label);
  reportPrecisionLoss(outputExpectation, rank, label);

  std::vector<int> topkIdx(metadataElements);
  std::vector<float> topkWeights(metadataElements);
  const size_t scaleElements = static_cast<size_t>(expectation.totalRows) * numScales;
  std::vector<float> scales(mxfp8 ? 0 : scaleElements);
  std::vector<uint8_t> scaleBytes(mxfp8 ? scaleElements : 0);
  if (metadataElements > 0) {
    MSCCLPP_CUDATHROW(
        cudaMemcpy(topkIdx.data(), receivedTopkIdx, metadataElements * sizeof(int), cudaMemcpyDeviceToHost));
    MSCCLPP_CUDATHROW(
        cudaMemcpy(topkWeights.data(), receivedTopkWeights, metadataElements * sizeof(float), cudaMemcpyDeviceToHost));
  }
  if (!scales.empty()) {
    MSCCLPP_CUDATHROW(cudaMemcpy(scales.data(), receivedScales, scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
  }
  if (!scaleBytes.empty()) {
    MSCCLPP_CUDATHROW(
        cudaMemcpy(scaleBytes.data(), runtime->outputScalesBuffer(), scaleBytes.size(), cudaMemcpyDeviceToHost));
  }
  int compactRow = 0;
  constexpr int LocalExperts = NumExperts / NumRanks;
  for (int source = 0; source < NumRanks; ++source) {
    int rankRow = 0;
    for (int token = 0; token < numTokensPerRank[source]; ++token) {
      const auto experts = routedExperts(source, token, NumExperts);
      const bool selected =
          std::any_of(experts.begin(), experts.end(), [&](int expert) { return expert / LocalExperts == rank; });
      if (!selected) continue;
      const int row =
          layout == mscclpp::ep::DispatchLayout::RANK_MAJOR ? source * maxTokensPerRank + rankRow++ : compactRow++;
      for (int topk = 0; topk < NumTopk; ++topk) {
        const int localExpert = experts[topk] / LocalExperts == rank ? experts[topk] % LocalExperts : -1;
        const size_t index = static_cast<size_t>(row) * NumTopk + topk;
        EXPECT_EQ(topkIdx[index], localExpert);
        EXPECT_EQ(topkWeights[index], localExpert >= 0 ? 1.0f / NumTopk : 0.0f);
      }
      for (int scale = 0; scale < numScales; ++scale) {
        const float value = testTokenValue(source, numTokensPerRank[source], token, valueModulo);
        const size_t index = static_cast<size_t>(row) * numScales + scale;
        if (mxfp8) {
          EXPECT_EQ(scaleBytes[index], mscclpp::test::referenceScale(std::abs(value)));
        } else {
          EXPECT_EQ(scales[index], value);
        }
      }
    }
  }

  if (prepared) {
    MSCCLPP_CUDATHROW(cudaMemsetAsync(buffers.topkIdx.data(), 0xff, buffers.topkIdx.bytes(), stream));
    preparation = prepare();
    operation();
    MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
    std::vector<int> counts(expectation.outputCount.size());
    std::vector<Bf16> output(static_cast<size_t>(numTokens) * hidden);
    MSCCLPP_CUDATHROW(
        cudaMemcpy(counts.data(), buffers.outputCount.data(), counts.size() * sizeof(int), cudaMemcpyDeviceToHost));
    MSCCLPP_CUDATHROW(
        cudaMemcpy(output.data(), buffers.output.data(), output.size() * sizeof(Bf16), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(std::all_of(counts.begin(), counts.end(), [](int value) { return value == 0; }));
    EXPECT_TRUE(
        std::all_of(output.begin(), output.end(), [](Bf16 value) { return static_cast<float>(value) == 0.0f; }));
  }

  communicator.bootstrap()->barrier();
  runtime.reset();
  communicator.bootstrap()->barrier();
}

template <typename Operation>
bool rejectsEpRequest(Operation operation) {
  try {
    operation();
  } catch (const EPException&) {
    return true;
  }
  return false;
}

void runGraphPerformance(mscclpp::Communicator& communicator, int rank, int dispatchBlocks, int combineBlocks,
                         mscclpp::ep::DispatchLayout layout, const std::string& perfLabel,
                         mscclpp::ep::DispatchDataType dataType = mscclpp::ep::DispatchDataType::BF16) {
  auto runtime =
      createRuntime(communicator, PerfTokens, PerfHidden, layout, mscclpp::ep::CombineMode::RANK_LOCAL_REDUCE);
  ASSERT_TRUE(runtime->isAvailable());
  runtime->initialize();

  const bool expertMajor = layout == mscclpp::ep::DispatchLayout::EXPERT_MAJOR;
  const bool mxfp8 = dataType == mscclpp::ep::DispatchDataType::MXFP8_E4M3;
  const int valueModulo = mxfp8 ? Mxfp8ValueModulo : 0;
  const auto expectation =
      makeOutputExpectation(rank, PerfTokens, valueModulo, layout, mscclpp::ep::CombineMode::RANK_LOCAL_REDUCE,
                            {.dispatchDataType = dataType});
  CudaStream stream;
  TestBuffers buffers(PerfTokens, PerfHidden);
  initializeTestBuffers(buffers, rank, PerfTokens, PerfHidden, stream, NumExperts, valueModulo);
  void* dispatchOutput = runtime->dispatchOutputBuffer();
  void* outputScales = mxfp8 ? runtime->outputScalesBuffer() : nullptr;
  void* combineInput = expertMajor ? dispatchOutput : runtime->combineInputBuffer();
  auto* outputTopkIdx = expertMajor ? nullptr : static_cast<int*>(runtime->outputTopkIdsBuffer());
  auto* outputTopkWeights = expertMajor ? nullptr : static_cast<float*>(runtime->outputTopkWeightsBuffer());

  auto dispatch = [&]() {
    return runtime->dispatch(mscclpp::ep::DispatchRequest{mscclpp::ep::LatencyDispatchRequest{
        .output = dispatchOutput,
        .outputScales = outputScales,
        .outputSrcInfo = expertMajor ? buffers.srcInfo.data() : nullptr,
        .outputTopkIdx = outputTopkIdx,
        .outputTopkWeights = outputTopkWeights,
        .outputLayoutRange = expertMajor ? buffers.layoutRange.data() : nullptr,
        .outputCount = buffers.outputCount.data(),
        .input = buffers.input.data(),
        .topkIdx = buffers.topkIdx.data(),
        .topkWeights = buffers.topkWeights.data(),
        .numTokens = PerfTokens,
        .maxTokensPerRank = PerfTokens,
        .invalidTokenExpertId = NumExperts,
        .quant = {.dispatchDataType = dataType},
        .numBlocks = dispatchBlocks,
        .stream = stream,
    }});
  };
  auto combine = [&](const mscclpp::ep::DispatchHandle& handle) {
    runtime->combine(mscclpp::ep::CombineRequest{mscclpp::ep::LatencyCombineRequest{
        .output = buffers.output.data(),
        .input = combineInput,
        .handle = handle,
        .numBlocks = combineBlocks,
        .stream = stream,
    }});
  };
  auto dispatchCombine = [&]() {
    const auto handle = dispatch();
    if (!expertMajor) {
      const int rows = NumRanks * PerfTokens;
      const size_t elements = static_cast<size_t>(rows) * PerfHidden;
      stageRankMajorExpertOutput<<<numBlocks(elements), Threads, 0, stream>>>(
          static_cast<Bf16*>(combineInput), dispatchOutput, static_cast<const uint8_t*>(outputScales), outputTopkIdx,
          outputTopkWeights, rank, rows, PerfHidden, false, NumExperts);
      MSCCLPP_CUDATHROW(cudaGetLastError());
    }
    combine(handle);
  };
  for (int iteration = 0; iteration < NumWarmups; ++iteration) dispatchCombine();
  MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
  assertCollectiveSuccess(checkOutput(buffers.output.data(), expectation, PerfHidden), perfLabel + " warmup");
  reportPrecisionLoss(expectation, rank, perfLabel);

  CudaGraph graph;
  graph.capture(stream, [&]() {
    for (int iteration = 0; iteration < PairsPerGraph; ++iteration) dispatchCombine();
  });
  for (int iteration = 0; iteration < NumWarmups; ++iteration) graph.launch(stream);
  MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));

  communicator.bootstrap()->barrier();
  cudaEvent_t start;
  cudaEvent_t end;
  MSCCLPP_CUDATHROW(cudaEventCreate(&start));
  MSCCLPP_CUDATHROW(cudaEventCreate(&end));
  MSCCLPP_CUDATHROW(cudaEventRecord(start, stream));
  for (int iteration = 0; iteration < NumGraphReplays; ++iteration) graph.launch(stream);
  MSCCLPP_CUDATHROW(cudaEventRecord(end, stream));
  MSCCLPP_CUDATHROW(cudaEventSynchronize(end));

  float elapsedMs;
  MSCCLPP_CUDATHROW(cudaEventElapsedTime(&elapsedMs, start, end));
  MSCCLPP_CUDATHROW(cudaEventDestroy(start));
  MSCCLPP_CUDATHROW(cudaEventDestroy(end));
  assertCollectiveSuccess(checkOutput(buffers.output.data(), expectation, PerfHidden), perfLabel + " replay");

  const double localMicroseconds = static_cast<double>(elapsedMs) * 1000.0 / (NumGraphReplays * PairsPerGraph);
  double maxMicroseconds = 0.0;
  MPI_Allreduce(&localMicroseconds, &maxMicroseconds, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0) {
    ::mscclpp::test::reportPerfResult(perfLabel, maxMicroseconds, "us/iter");
  }

  graph.reset();
  runtime.reset();
  communicator.bootstrap()->barrier();
}

void runThroughputPerformance(mscclpp::ep::MoERuntime& runtime, mscclpp::Communicator& communicator, int rank,
                              int numTokens, int dispatchBlocks, int combineBlocks,
                              mscclpp::ep::DispatchDataType dataType, cudaStream_t stream) {
  using namespace mscclpp::ep;
  constexpr int Warmups = 3;
  constexpr int Iterations = 200;
  const bool fp8 = dataType == DispatchDataType::FP8_E4M3;

  const size_t elements = static_cast<size_t>(numTokens) * PerfHidden;
  mscclpp::GpuBuffer<Bf16> input(elements);
  mscclpp::GpuBuffer<Bf16> output(elements);
  mscclpp::GpuBuffer<Fp8E4M3> fp8Input(fp8 ? elements : 1);
  mscclpp::GpuBuffer<float> inputScales(fp8 ? static_cast<size_t>(numTokens) * (PerfHidden / 128) : 1);
  std::vector<int64_t> routes(static_cast<size_t>(numTokens) * NumTopk);
  for (int token = 0; token < numTokens; ++token) {
    const auto experts = routedExperts(rank, token, NumExperts);
    std::copy(experts.begin(), experts.end(), routes.begin() + static_cast<size_t>(token) * NumTopk);
  }
  mscclpp::GpuBuffer<int64_t> topkIdx(routes.size());
  mscclpp::GpuBuffer<float> topkWeights(routes.size());
  mscclpp::gpuMemcpy<int64_t>(topkIdx.data(), routes.data(), routes.size(), cudaMemcpyHostToDevice);
  initializeInputs<<<numBlocks(elements), Threads, 0, stream>>>(input.data(), topkWeights.data(), rank, numTokens,
                                                                PerfHidden, 32);
  MSCCLPP_CUDATHROW(cudaGetLastError());
  if (fp8) {
    initializeThroughputFp8<<<numBlocks(elements), Threads, 0, stream>>>(fp8Input.data(), inputScales.data(),
                                                                         input.data(), numTokens, PerfHidden);
    MSCCLPP_CUDATHROW(cudaGetLastError());
  }
  // Prepare representative BF16 expert results outside timing, including for FP8 dispatch.
  auto* expertInput = static_cast<Bf16*>(runtime.combineInputBuffer());
  for (int peer = 0; peer < NumRanks; ++peer) {
    MSCCLPP_CUDATHROW(cudaMemcpyAsync(expertInput + static_cast<size_t>(peer) * elements, input.data(),
                                      elements * sizeof(Bf16), cudaMemcpyDeviceToDevice, stream));
  }
  MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));

  ThroughputDispatchRequest request{
      .input = fp8 ? static_cast<const void*>(fp8Input.data()) : input.data(),
      .inputScales = fp8 ? inputScales.data() : nullptr,
      .topkIdx = topkIdx.data(),
      .topkWeights = topkWeights.data(),
      .numTokens = numTokens,
      .maxTokensPerRank = numTokens,
      .dispatchDataType = dataType,
      .numBlocks = dispatchBlocks,
      .stream = stream,
      .prepareHandle = {},
  };
  auto operation = [&] {
    const auto handle = runtime.dispatch(DispatchRequest{request});
    runtime.combine(CombineRequest{ThroughputCombineRequest{
        .output = output.data(),
        .handle = handle,
        .numBlocks = combineBlocks,
        .stream = stream,
    }});
  };
  for (const bool cached : {false, true}) {
    if (cached) {
      request.prepareHandle = runtime.prepare({topkIdx.data(), numTokens, numTokens, dispatchBlocks, stream});
    }
    for (int iteration = 0; iteration < Warmups; ++iteration) operation();
    MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));

    communicator.bootstrap()->barrier();

    cudaEvent_t start;
    cudaEvent_t end;
    MSCCLPP_CUDATHROW(cudaEventCreate(&start));
    MSCCLPP_CUDATHROW(cudaEventCreate(&end));
    MSCCLPP_CUDATHROW(cudaEventRecord(start, stream));
    for (int iteration = 0; iteration < Iterations; ++iteration) operation();
    MSCCLPP_CUDATHROW(cudaEventRecord(end, stream));
    MSCCLPP_CUDATHROW(cudaEventSynchronize(end));
    float elapsedMs;
    MSCCLPP_CUDATHROW(cudaEventElapsedTime(&elapsedMs, start, end));
    MSCCLPP_CUDATHROW(cudaEventDestroy(start));
    MSCCLPP_CUDATHROW(cudaEventDestroy(end));

    const double localMicroseconds = static_cast<double>(elapsedMs) * 1000.0 / Iterations;
    double maxMicroseconds = 0.0;
    MPI_Allreduce(&localMicroseconds, &maxMicroseconds, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (rank == 0) {
      const std::string label =
          std::string("throughput-dispatch-combine/eager/token-major/format=") + (fp8 ? "fp8-e4m3" : "bf16") +
          "/tokens=" + std::to_string(numTokens) + "/dispatch_blocks=" + std::to_string(dispatchBlocks) +
          "/combine_blocks=" + std::to_string(combineBlocks) + "/preparation=" + (cached ? "cached" : "automatic");
      ::mscclpp::test::reportPerfResult(label, maxMicroseconds, "us/D+C");
    }
    communicator.bootstrap()->barrier();
  }
}

}  // namespace

class MoERuntimeTest : public CommunicatorTestBase {
 protected:
  void SetUp() override {
    if (gEnv->worldSize != NumRanks || gEnv->nRanksPerNode != NumRanks) {
      SKIP_TEST() << "MoE runtime tests require exactly eight GPUs on one node";
    }

    const int localRank = rankToLocalRank(gEnv->rank);
    MSCCLPP_CUDATHROW(cudaSetDevice(localRank));
    int major;
    MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, localRank));
    if (major < 9) {
      SKIP_TEST() << "MoE runtime tests require SM90 or newer";
    }
    int numSms;
    MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&numSms, cudaDevAttrMultiProcessorCount, localRank));
    dispatchBlocks_ = std::min(numSms, 130);
    combineBlocks_ = std::min(numSms, 128);
    ASSERT_GE(dispatchBlocks_, NumRanks + 2);
    ASSERT_GT(combineBlocks_, 1);

    setNumRanksToUse(NumRanks);
    CommunicatorTestBase::SetUp();
  }

  int dispatchBlocks_ = 0;
  int combineBlocks_ = 0;
};

TEST(MoERuntimeTest, InitializationAndModeValidation) {
  for (const int numTopk : {0, 17}) {
    ASSERT_TRUE(rejectsEpRequest([&] {
      mscclpp::ep::MoERuntime invalid(*communicator, mscclpp::ep::MoEMode::THROUGHPUT, CorrectnessTokens,
                                      CorrectnessHidden, NumExperts, numTopk, mscclpp::ep::DispatchLayout::TOKEN_MAJOR);
    }));
  }
  auto throughputRuntime = std::make_unique<mscclpp::ep::MoERuntime>(*communicator, mscclpp::ep::MoEMode::THROUGHPUT,
                                                                     CorrectnessTokens, CorrectnessHidden, NumExperts,
                                                                     NumTopk, mscclpp::ep::DispatchLayout::TOKEN_MAJOR);
  ASSERT_TRUE(throughputRuntime->mode() == mscclpp::ep::MoEMode::THROUGHPUT);
  ASSERT_TRUE(throughputRuntime->isAvailable());
  throughputRuntime->initialize();
  ASSERT_NE(throughputRuntime->dispatchOutputBuffer(), nullptr);
  ASSERT_NE(throughputRuntime->combineInputBuffer(), nullptr);
  ASSERT_NE(throughputRuntime->outputTopkIdsBuffer(), nullptr);
  ASSERT_NE(throughputRuntime->outputTopkWeightsBuffer(), nullptr);
  ASSERT_NE(throughputRuntime->outputScalesBuffer(), nullptr);
  ASSERT_NE(throughputRuntime->combineInputBuffer(), throughputRuntime->dispatchOutputBuffer());

  auto runtime = createRuntime(*communicator, CorrectnessTokens, CorrectnessHidden,
                               mscclpp::ep::DispatchLayout::RANK_MAJOR, mscclpp::ep::CombineMode::DIRECT_SEND);
  ASSERT_TRUE(runtime->mode() == mscclpp::ep::MoEMode::LATENCY);
  ASSERT_TRUE(runtime->isAvailable());
  ASSERT_EQ(runtime->rank(), gEnv->rank);
  ASSERT_EQ(runtime->numRanks(), NumRanks);
  ASSERT_EQ(runtime->numRanksPerIpcDomain(), NumRanks);
  runtime->initialize();

  ASSERT_NE(runtime->dispatchOutputBuffer(), nullptr);
  ASSERT_NE(runtime->outputTopkIdsBuffer(), nullptr);
  ASSERT_NE(runtime->outputTopkWeightsBuffer(), nullptr);
  ASSERT_NE(runtime->outputScalesBuffer(), nullptr);
  ASSERT_NE(runtime->combineInputBuffer(), nullptr);
  ASSERT_NE(runtime->combineInputBuffer(), runtime->dispatchOutputBuffer());

  ASSERT_TRUE(rejectsEpRequest([&] {
    mscclpp::ep::LatencyDispatchRequest request{};
    request.output = runtime->dispatchOutputBuffer();
    request.outputTopkIdx = static_cast<int*>(runtime->outputTopkIdsBuffer());
    request.outputTopkWeights = static_cast<float*>(runtime->outputTopkWeightsBuffer());
    request.maxTokensPerRank = 1;
    request.quant.dispatchDataType = mscclpp::ep::DispatchDataType::MXFP8_E4M3;
    runtime->dispatch(mscclpp::ep::DispatchRequest{request});
  }));
  ASSERT_TRUE(rejectsEpRequest([&] {
    mscclpp::ep::LatencyDispatchRequest request{};
    request.output = runtime->dispatchOutputBuffer();
    request.outputTopkIdx = static_cast<int*>(runtime->outputTopkIdsBuffer());
    request.outputTopkWeights = static_cast<float*>(runtime->outputTopkWeightsBuffer());
    request.maxTokensPerRank = 1;
    request.quant.dispatchDataType = mscclpp::ep::DispatchDataType::BF16;
    request.quant.inputMode = mscclpp::ep::QuantConfig::InputMode::QUANTIZE;
    runtime->dispatch(mscclpp::ep::DispatchRequest{request});
  }));
  ASSERT_TRUE(rejectsEpRequest([&] {
    mscclpp::ep::LatencyDispatchRequest request{};
    request.output = runtime->dispatchOutputBuffer();
    request.outputTopkIdx = static_cast<int*>(runtime->outputTopkIdsBuffer());
    request.outputTopkWeights = static_cast<float*>(runtime->outputTopkWeightsBuffer());
    request.maxTokensPerRank = 1;
    request.quant.combineDataType = mscclpp::ep::DispatchDataType::MXFP8_E4M3;
    runtime->dispatch(mscclpp::ep::DispatchRequest{request});
  }));
  ASSERT_TRUE(rejectsEpRequest([&] {
    mscclpp::ep::LatencyDispatchRequest request{};
    request.output = runtime->dispatchOutputBuffer();
    request.outputTopkIdx = static_cast<int*>(runtime->outputTopkIdsBuffer());
    request.outputTopkWeights = static_cast<float*>(runtime->outputTopkWeightsBuffer());
    request.maxTokensPerRank = 1;
    request.quant.combineDataType = mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC;
    runtime->dispatch(mscclpp::ep::DispatchRequest{request});
  }));
  for (const float scale : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::denorm_min()}) {
    ASSERT_TRUE(rejectsEpRequest([&] {
      mscclpp::ep::LatencyDispatchRequest request{};
      request.maxTokensPerRank = 1;
      request.quant.dispatchDataType = mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC;
      request.quant.scale = {0.5f, scale};
      request.quant.combineDataType = mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC;
      runtime->dispatch(mscclpp::ep::DispatchRequest{request});
    }));
  }
  ASSERT_TRUE(rejectsEpRequest([&] {
    mscclpp::ep::LatencyDispatchRequest request{};
    request.maxTokensPerRank = 1;
    request.quant.scale = {1.0f, 1.0f};
    runtime->dispatch(mscclpp::ep::DispatchRequest{request});
  }));
  ASSERT_TRUE(rejectsEpRequest([&] {
    mscclpp::ep::LatencyDispatchRequest request{};
    request.output = runtime->dispatchOutputBuffer();
    request.outputTopkIdx = static_cast<int*>(runtime->outputTopkIdsBuffer());
    request.outputTopkWeights = static_cast<float*>(runtime->outputTopkWeightsBuffer());
    request.maxTokensPerRank = 1;
    request.quant.dispatchDataType = mscclpp::ep::DispatchDataType::FP8_E4M3;
    runtime->dispatch(mscclpp::ep::DispatchRequest{request});
  }));
  ASSERT_TRUE(rejectsEpRequest([&] {
    mscclpp::ep::ThroughputDispatchRequest request{};
    request.maxTokensPerRank = 1;
    request.numBlocks = dispatchBlocks_;
    request.dispatchDataType = mscclpp::ep::DispatchDataType::MXFP8_E4M3;
    throughputRuntime->dispatch(mscclpp::ep::DispatchRequest{request});
  }));

  bool rejectedDispatch = false;
  try {
    runtime->dispatch(mscclpp::ep::DispatchRequest{mscclpp::ep::ThroughputDispatchRequest{}});
  } catch (const EPException&) {
    rejectedDispatch = true;
  }
  ASSERT_TRUE(rejectedDispatch);

  bool rejectedCombine = false;
  try {
    runtime->combine(mscclpp::ep::CombineRequest{mscclpp::ep::ThroughputCombineRequest{}});
  } catch (const EPException&) {
    rejectedCombine = true;
  }
  ASSERT_TRUE(rejectedCombine);

  bool rejectedLatencyDispatch = false;
  try {
    throughputRuntime->dispatch(mscclpp::ep::DispatchRequest{mscclpp::ep::LatencyDispatchRequest{}});
  } catch (const EPException&) {
    rejectedLatencyDispatch = true;
  }
  ASSERT_TRUE(rejectedLatencyDispatch);

  bool rejectedLatencyCombine = false;
  try {
    throughputRuntime->combine(mscclpp::ep::CombineRequest{mscclpp::ep::LatencyCombineRequest{}});
  } catch (const EPException&) {
    rejectedLatencyCombine = true;
  }
  ASSERT_TRUE(rejectedLatencyCombine);

  communicator->bootstrap()->barrier();
  throughputRuntime.reset();
  runtime.reset();
  communicator->bootstrap()->barrier();
}

TEST(MoERuntimeTest, DispatchCombineCorrectness) {
  // Ten dispatch blocks leave eight payload blocks: up to 8 tokens use one 16-warp group, 9-16 tokens use two 8-warp
  // groups with separate staging slots and barriers, and more tokens make each group reuse its slot. Hidden 9216 needs
  // several quantization iterations per thread. Uneven counts add an empty source rank and both sides of each limit.
  constexpr int MultiGroupDispatchBlocks = 10;
  constexpr int MultiGroupTokens = 19;
  constexpr int MultiGroupHidden = 9216;
  constexpr std::array<int, NumRanks> UnevenTokens = {MultiGroupTokens, 0, 17, 8, 9, 1, 16, 18};
  for (const auto combineMode : {mscclpp::ep::CombineMode::RANK_LOCAL_REDUCE, mscclpp::ep::CombineMode::DIRECT_SEND}) {
    runCorrectnessCase(*communicator, gEnv->rank, 0, 0, mscclpp::ep::DispatchLayout::EXPERT_MAJOR, combineMode,
                       mscclpp::ep::DispatchDataType::BF16);
    runCorrectnessCase(*communicator, gEnv->rank, 0, 0, mscclpp::ep::DispatchLayout::EXPERT_MAJOR, combineMode,
                       mscclpp::ep::DispatchDataType::FP8_E4M3);
    runCorrectnessCase(*communicator, gEnv->rank, 0, 0, mscclpp::ep::DispatchLayout::RANK_MAJOR, combineMode,
                       mscclpp::ep::DispatchDataType::BF16);
    for (const auto inputMode :
         {mscclpp::ep::QuantConfig::InputMode::PREQUANTIZED, mscclpp::ep::QuantConfig::InputMode::QUANTIZE}) {
      runCorrectnessCase(*communicator, gEnv->rank, 0, 0, mscclpp::ep::DispatchLayout::RANK_MAJOR, combineMode,
                         mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC, CorrectnessHidden,
                         uniformTokens(CorrectnessTokens), inputMode);
      runCorrectnessCase(*communicator, gEnv->rank, 0, 0, mscclpp::ep::DispatchLayout::RANK_MAJOR, combineMode,
                         mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC, CorrectnessHidden,
                         uniformTokens(CorrectnessTokens), inputMode, mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC);
      runCorrectnessCase(*communicator, gEnv->rank, 0, 0, mscclpp::ep::DispatchLayout::RANK_MAJOR, combineMode,
                         mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC, CorrectnessHidden,
                         uniformTokens(CorrectnessTokens), inputMode, mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC,
                         0.25f);
    }
    runCorrectnessCase(*communicator, gEnv->rank, 0, 0, mscclpp::ep::DispatchLayout::RANK_MAJOR, combineMode,
                       mscclpp::ep::DispatchDataType::MXFP8_E4M3);
    for (const int hidden : {256, 4352, 5376}) {
      runCorrectnessCase(*communicator, gEnv->rank, 0, 0, mscclpp::ep::DispatchLayout::RANK_MAJOR, combineMode,
                         mscclpp::ep::DispatchDataType::MXFP8_E4M3, hidden);
    }
    for (const auto& numTokensPerRank : {uniformTokens(MultiGroupTokens), UnevenTokens}) {
      runCorrectnessCase(*communicator, gEnv->rank, MultiGroupDispatchBlocks, 0,
                         mscclpp::ep::DispatchLayout::RANK_MAJOR, combineMode,
                         mscclpp::ep::DispatchDataType::MXFP8_E4M3, MultiGroupHidden, numTokensPerRank);
      runCorrectnessCase(*communicator, gEnv->rank, MultiGroupDispatchBlocks, 0,
                         mscclpp::ep::DispatchLayout::RANK_MAJOR, combineMode,
                         mscclpp::ep::DispatchDataType::FP8_E4M3_STATIC, MultiGroupHidden, numTokensPerRank,
                         mscclpp::ep::QuantConfig::InputMode::QUANTIZE);
    }
  }
}

TEST(MoERuntimeTest, ThroughputCorrectness) {
  using namespace mscclpp::ep;
  // Exceed the capped launch grid for both MXFP8 initialization and expert-output staging.
  runThroughputCorrectnessCase(*communicator, gEnv->rank, dispatchBlocks_, combineBlocks_, DispatchLayout::RANK_MAJOR,
                               {.usePreparation = true,
                                .numTokens = 129,
                                .hidden = 9216,
                                .runtimeCapacity = 160,
                                .dataType = DispatchDataType::MXFP8_E4M3});
  for (const auto layout : {DispatchLayout::TOKEN_MAJOR, DispatchLayout::RANK_MAJOR}) {
    for (const auto dataType : {DispatchDataType::BF16, DispatchDataType::FP8_E4M3, DispatchDataType::MXFP8_E4M3}) {
      runThroughputCorrectnessCase(*communicator, gEnv->rank, dispatchBlocks_, combineBlocks_, layout,
                                   {.runtimeCapacity = 2 * CorrectnessTokens, .dataType = dataType});
      runThroughputCorrectnessCase(
          *communicator, gEnv->rank, dispatchBlocks_, combineBlocks_, layout,
          {.usePreparation = true, .runtimeCapacity = 2 * CorrectnessTokens, .dataType = dataType});
      for (const bool prepared : {false, true}) {
        runThroughputCorrectnessCase(*communicator, gEnv->rank, dispatchBlocks_, combineBlocks_, layout,
                                     {.usePreparation = prepared,
                                      .runtimeCapacity = 2 * CorrectnessTokens,
                                      .dataType = dataType,
                                      .varyTokensByRank = true});
      }
      runThroughputCorrectnessCase(*communicator, gEnv->rank, 3, combineBlocks_, layout,
                                   {.numTokens = 67, .hidden = 9216, .runtimeCapacity = 96, .dataType = dataType});
    }
    for (const int hidden : {32, 96, 2080}) {
      runThroughputCorrectnessCase(
          *communicator, gEnv->rank, dispatchBlocks_, combineBlocks_, layout,
          {.usePreparation = true, .hidden = hidden, .dataType = DispatchDataType::MXFP8_E4M3});
    }
    for (const int tokens : {1025, 4097}) {
      runThroughputCorrectnessCase(*communicator, gEnv->rank, 24, combineBlocks_, layout,
                                   {.numTokens = tokens, .hidden = 136, .runtimeCapacity = tokens + 31});
    }
  }

  constexpr int Tokens = 5;
  constexpr int Hidden = 136;
  constexpr int ExpertsPerRank = 129;  // Cross the 128-thread count-exchange boundary.
  CudaStream stream;
  std::vector<Bf16> input(Tokens * Hidden);
  for (size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<Bf16>(gEnv->rank * Tokens + index / Hidden + 1);
  }
  mscclpp::GpuBuffer<Bf16> deviceInput(input.size());
  mscclpp::GpuBuffer<Bf16> deviceOutput(input.size());
  mscclpp::gpuMemcpy<Bf16>(deviceInput.data(), input.data(), input.size(), cudaMemcpyHostToDevice);

  for (const auto layout : {DispatchLayout::TOKEN_MAJOR, DispatchLayout::RANK_MAJOR}) {
    for (const int numTopk : {1, 2, 3, 4, 5, 8, 9, 16}) {
      auto runtime = std::make_unique<MoERuntime>(*communicator, MoEMode::THROUGHPUT, Tokens, Hidden,
                                                  ExpertsPerRank * NumRanks, numTopk, layout);
      runtime->initialize();
      std::vector<int64_t> routes(Tokens * numTopk);
      std::array<int, Tokens> numDestinations{};
      // Cover unordered destinations, repeated ranks, mixed invalid entries, and empty routes.
      for (int token = 0; token < Tokens; ++token) {
        std::array<bool, NumRanks> selectedRanks{};
        for (int topk = 0; topk < numTopk; ++topk) {
          int peer = (gEnv->rank + numTopk * NumRanks - 1 - topk) % NumRanks;
          if (token == 1) peer = (gEnv->rank + 3) % NumRanks;
          if (token == 2) peer = (gEnv->rank + topk % 2) % NumRanks;
          const bool valid = token != 3 && (token != 2 || topk % 3 != 0) && (token != 4 || topk == numTopk - 1);
          const int expert = peer * ExpertsPerRank + ExpertsPerRank - 1 - topk;
          routes[token * numTopk + topk] = valid ? expert : (token == 3 ? int64_t{1} << 32 : -1);
          if (valid && !selectedRanks[peer]) {
            selectedRanks[peer] = true;
            ++numDestinations[token];
          }
        }
      }
      mscclpp::GpuBuffer<int64_t> deviceRoutes(routes.size());
      mscclpp::GpuBuffer<int> deviceCounts(ExpertsPerRank);
      mscclpp::gpuMemcpy<int64_t>(deviceRoutes.data(), routes.data(), routes.size(), cudaMemcpyHostToDevice);
      PrepareHandle preparation;
      if (layout == DispatchLayout::TOKEN_MAJOR) {
        preparation = runtime->prepare({.topkIdx = deviceRoutes.data(),
                                        .numTokens = Tokens,
                                        .maxTokensPerRank = Tokens,
                                        .numBlocks = dispatchBlocks_,
                                        .stream = stream,
                                        .outputCount = deviceCounts.data()});
      }
      const auto handle = runtime->dispatch(DispatchRequest{ThroughputDispatchRequest{
          .input = deviceInput.data(),
          .inputScales = nullptr,
          .topkIdx = deviceRoutes.data(),
          .topkWeights = nullptr,
          .numTokens = Tokens,
          .maxTokensPerRank = Tokens,
          .dispatchDataType = DispatchDataType::BF16,
          .numBlocks = dispatchBlocks_,
          .stream = stream,
          .prepareHandle = preparation,
      }});
      MSCCLPP_CUDATHROW(cudaMemcpyAsync(runtime->combineInputBuffer(), runtime->dispatchOutputBuffer(),
                                        static_cast<size_t>(NumRanks) * Tokens * Hidden * sizeof(Bf16),
                                        cudaMemcpyDeviceToDevice, stream));
      runtime->combine(CombineRequest{ThroughputCombineRequest{
          .output = deviceOutput.data(),
          .handle = handle,
          .numBlocks = numTopk == 5 ? std::min(combineBlocks_, 24) : combineBlocks_,
          .stream = stream,
      }});
      MSCCLPP_CUDATHROW(cudaStreamSynchronize(stream));
      communicator->bootstrap()->barrier();
      std::vector<Bf16> output(input.size());
      mscclpp::gpuMemcpy<Bf16>(output.data(), deviceOutput.data(), output.size(), cudaMemcpyDeviceToHost);
      if (layout == DispatchLayout::TOKEN_MAJOR) {
        std::array<int, ExpertsPerRank> counts{};
        mscclpp::gpuMemcpy<int>(counts.data(), deviceCounts.data(), counts.size(), cudaMemcpyDeviceToHost);
        EXPECT_EQ(counts.front(), 0);
        // Expert 128 receives tokens 0 and 1, plus token 4 when top-k is one.
        EXPECT_EQ(counts.back(), numTopk == 1 ? 3 : 2);
      }
      for (size_t index = 0; index < output.size(); ++index) {
        EXPECT_EQ(static_cast<float>(output[index]),
                  static_cast<float>(input[index]) * numDestinations[index / Hidden]);
      }
      runtime.reset();
      communicator->bootstrap()->barrier();
    }
  }
}

PERF_TEST(MoERuntimeTest, GraphDispatchCombine32Tokens) {
  runGraphPerformance(*communicator, gEnv->rank, dispatchBlocks_, combineBlocks_,
                      mscclpp::ep::DispatchLayout::EXPERT_MAJOR, "expert-major 32 tokens/rank graph D+C");
}

PERF_TEST(MoERuntimeTest, GraphRankMajorDispatchCombine32Tokens) {
  runGraphPerformance(*communicator, gEnv->rank, dispatchBlocks_, combineBlocks_,
                      mscclpp::ep::DispatchLayout::RANK_MAJOR, "rank-major 32 tokens/rank graph D+weighted staging+C");
  runGraphPerformance(
      *communicator, gEnv->rank, dispatchBlocks_, combineBlocks_, mscclpp::ep::DispatchLayout::RANK_MAJOR,
      "rank-major mxfp8 32 tokens/rank graph D+weighted staging+C", mscclpp::ep::DispatchDataType::MXFP8_E4M3);
}

PERF_TEST(MoERuntimeTest, ThroughputPerformance) {
  auto runtime = createThroughputRuntime(*communicator, 4096, PerfHidden, mscclpp::ep::DispatchLayout::TOKEN_MAJOR);
  ASSERT_TRUE(runtime->isAvailable());
  runtime->initialize();
  CudaStream stream;
  for (const int tokens : {1024, 2048, 4096}) {
    for (const int blocks : {24, dispatchBlocks_}) {
      const int combineBlocks = blocks == 24 ? std::min(32, combineBlocks_) : combineBlocks_;
      for (const auto dataType : {mscclpp::ep::DispatchDataType::BF16, mscclpp::ep::DispatchDataType::FP8_E4M3}) {
        runThroughputPerformance(*runtime, *communicator, gEnv->rank, tokens, blocks, combineBlocks, dataType, stream);
      }
    }
  }
  runtime.reset();
  communicator->bootstrap()->barrier();
}
