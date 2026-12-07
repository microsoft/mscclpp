// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_DOCA_CHANNEL_ERRORS_CUH_
#define MSCCLPP_TEST_DOCA_CHANNEL_ERRORS_CUH_

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "stock_experiment_config.hpp"

#if defined(MSCCLPP_DOCA_STOCK_COLD_PATHS)
#define MSCCLPP_DOCA_ERROR_INLINE __noinline__
#else
#define MSCCLPP_DOCA_ERROR_INLINE __forceinline__
#endif

namespace mscclpp::test::detail {

static __device__ MSCCLPP_DOCA_ERROR_INLINE void sendTimeout(uint64_t ticket) {
  printf("Packet send CQ timeout: ticket=%llu\n", static_cast<unsigned long long>(ticket));
  __trap();
}

static __device__ MSCCLPP_DOCA_ERROR_INLINE void sendError(uint64_t ticket, int status) {
  printf("Packet send CQ error: ticket=%llu status=%d\n", static_cast<unsigned long long>(ticket), status);
  __trap();
}

static __device__ MSCCLPP_DOCA_ERROR_INLINE void packetWriteError(size_t offset, size_t bytes) {
  printf("Invalid packet WRITE: offset=%llu bytes=%llu\n", static_cast<unsigned long long>(offset),
         static_cast<unsigned long long>(bytes));
  __trap();
}

static __device__ MSCCLPP_DOCA_ERROR_INLINE void rawWriteError(size_t source, size_t destination, size_t bytes) {
  printf("Invalid raw WRITE: source=%llu destination=%llu bytes=%llu\n", static_cast<unsigned long long>(source),
         static_cast<unsigned long long>(destination), static_cast<unsigned long long>(bytes));
  __trap();
}

static __device__ MSCCLPP_DOCA_ERROR_INLINE void receiveError(int status) {
  printf("Immediate receive CQ error: status=%d\n", status);
  __trap();
}

static __device__ MSCCLPP_DOCA_ERROR_INLINE void sequenceError(uint32_t opcode, uint32_t observed, uint32_t expected) {
  printf("Immediate sequence mismatch: opcode=%u observed=%u expected=%u\n", opcode, observed, expected);
  __trap();
}

static __device__ MSCCLPP_DOCA_ERROR_INLINE void receiveTimeout(uint64_t expected) {
  printf("Immediate receive timeout: expected=%llu\n", static_cast<unsigned long long>(expected));
  __trap();
}

}  // namespace mscclpp::test::detail

#undef MSCCLPP_DOCA_ERROR_INLINE

#endif  // MSCCLPP_TEST_DOCA_CHANNEL_ERRORS_CUH_
