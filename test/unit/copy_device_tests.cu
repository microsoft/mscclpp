// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <mscclpp/copy_device.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <string>
#include <vector>

#include "../framework.hpp"

namespace {

constexpr int kGuard = 64;    // integers before and after the destination region
constexpr int kMaxInts = 32;  // largest copy in this test, in integers
constexpr int kBufInts = kGuard + kMaxInts + kGuard;
constexpr int kSentinel = -1;

template <int Alignment>
__global__ void kernelCopy(int* dst, int* src, int offsetInts, uint64_t bytes) {
  mscclpp::copy<Alignment, true>(dst + kGuard + offsetInts, src + kGuard + offsetInts, bytes, threadIdx.x, blockDim.x);
}

template <int Alignment>
void checkCopy() {
  auto src = mscclpp::GpuBuffer<int>(kBufInts).memory();
  auto dst = mscclpp::GpuBuffer<int>(kBufInts).memory();
  std::vector<int> hostSrc(kBufInts);
  for (int i = 0; i < kBufInts; ++i) hostSrc[i] = i + 1;
  MSCCLPP_CUDATHROW(cudaMemcpy(src.get(), hostSrc.data(), kBufInts * sizeof(int), cudaMemcpyHostToDevice));

  const std::vector<int> sentinel(kBufInts, kSentinel);
  std::vector<int> out(kBufInts);
  // Destinations misaligned by 0-12 bytes, copies of 0-kMaxInts integers. Short copies to a misaligned destination
  // end before the next aligned address.
  for (int offsetInts = 0; offsetInts < 4; ++offsetInts) {
    for (int nInts = 0; nInts <= kMaxInts - offsetInts; ++nInts) {
      MSCCLPP_CUDATHROW(cudaMemcpy(dst.get(), sentinel.data(), kBufInts * sizeof(int), cudaMemcpyHostToDevice));
      kernelCopy<Alignment><<<1, 64>>>(dst.get(), src.get(), offsetInts, nInts * sizeof(int));
      MSCCLPP_CUDATHROW(cudaGetLastError());
      MSCCLPP_CUDATHROW(cudaDeviceSynchronize());
      MSCCLPP_CUDATHROW(cudaMemcpy(out.data(), dst.get(), kBufInts * sizeof(int), cudaMemcpyDeviceToHost));
      const int begin = kGuard + offsetInts;
      for (int i = 0; i < kBufInts; ++i) {
        const int expected = (i >= begin && i < begin + nInts) ? hostSrc[i] : kSentinel;
        if (out[i] != expected) {
          // Report the first wrong integer with the case that produced it.
          std::string failure = "Alignment=" + std::to_string(Alignment) + " offsetInts=" + std::to_string(offsetInts) +
                                " nInts=" + std::to_string(nInts) + " index=" + std::to_string(i);
          ASSERT_EQ(failure, std::string());
        }
      }
    }
  }
}

}  // namespace

TEST(CopyDeviceTest, Alignment4) { checkCopy<4>(); }

TEST(CopyDeviceTest, Alignment8) { checkCopy<8>(); }

TEST(CopyDeviceTest, Alignment16) { checkCopy<16>(); }
