// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mscclpp/gpu.hpp>
#include <mscclpp/poll_device.hpp>

namespace {

__global__ void assertCondition(bool condition, int* result) {
  int evaluations = 0;
  if (condition)
    MSCCLPP_ASSERT_DEVICE(++evaluations == 1, "assert-device regression");
  else
    MSCCLPP_ASSERT_DEVICE(condition, "assert-device regression");

  int iterations = 0;
  POLL_MAYBE_JAILBREAK(++iterations < 3, 5);
  POLL_MAYBE_JAILBREAK(++iterations < 6, -1);
  OR_POLL_MAYBE_JAILBREAK(++iterations < 9, true, 5);
  OR_POLL_MAYBE_JAILBREAK(++iterations < 12, true, -1);
  *result = evaluations == 1 && iterations == 12;
}

__global__ void pollTimeout(bool useOr, int* result) {
  int iterations = 0;
  if (useOr) {
    OR_POLL_MAYBE_JAILBREAK(++iterations < 8, true, 2);
  } else {
    POLL_MAYBE_JAILBREAK(++iterations < 8, 2);
  }
  *result = iterations;
}

bool check(cudaError_t status) {
  if (status == cudaSuccess) return true;
  std::fprintf(stderr, "GPU operation failed: %s\n", cudaGetErrorString(status));
  return false;
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc != 2 || (std::strcmp(argv[1], "pass") != 0 && std::strcmp(argv[1], "fail") != 0 &&
                    std::strcmp(argv[1], "poll") != 0 && std::strcmp(argv[1], "or_poll") != 0)) {
    std::fprintf(stderr, "Expected pass, fail, poll, or_poll\n");
    return EXIT_FAILURE;
  }
  const bool pass = std::strcmp(argv[1], "pass") == 0;
  int* result = nullptr;
  if (!check(cudaMalloc(&result, sizeof(int)))) return EXIT_FAILURE;
  if (pass || std::strcmp(argv[1], "fail") == 0) {
    assertCondition<<<1, 1>>>(pass, result);
  } else {
    pollTimeout<<<1, 1>>>(std::strcmp(argv[1], "or_poll") == 0, result);
  }
  if (!check(cudaGetLastError())) return EXIT_FAILURE;
  const auto status = cudaDeviceSynchronize();
  if (!pass) {
    if (status == cudaSuccess) {
      std::fprintf(stderr, "Expected a device failure, but the kernel completed\n");
      return EXIT_FAILURE;
    }
#if defined(DEBUG_BUILD)
#if defined(MSCCLPP_DEVICE_HIP)
    const bool expected = status == hipErrorAssert;
#else
    const bool expected = status == cudaErrorAssert;
#endif
#else
#if defined(MSCCLPP_DEVICE_HIP)
    const bool expected = status == hipErrorIllegalAddress || status == hipErrorLaunchFailure;
#else
    const bool expected = status == cudaErrorIllegalInstruction || status == cudaErrorLaunchFailure;
#endif
#endif
    if (!expected) {
      std::fprintf(stderr, "Unexpected device failure: %s\n", cudaGetErrorString(status));
      return EXIT_FAILURE;
    }
    std::printf("Observed expected device failure: %s\n", cudaGetErrorString(status));
    return EXIT_SUCCESS;
  }
  if (!check(status)) return EXIT_FAILURE;
  int hostResult = 0;
  if (!check(cudaMemcpy(&hostResult, result, sizeof(int), cudaMemcpyDeviceToHost))) return EXIT_FAILURE;
  if (!check(cudaFree(result))) return EXIT_FAILURE;
  if (hostResult != 1) {
    std::fprintf(stderr, "Assertion evaluation or bounded/disabled polling changed\n");
    return EXIT_FAILURE;
  }
  std::puts("Assertion evaluated once; bounded and disabled polling succeeded");
  return EXIT_SUCCESS;
}
