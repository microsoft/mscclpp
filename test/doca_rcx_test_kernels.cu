// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <mscclpp/doca_rcx_primitives.hpp>

#include "doca_rcx_test_kernels.hpp"

namespace mscclpp::test {
namespace {

__global__ void initialize(detail::DocaRcxDeviceHandle handle, int* result) { *result = handle.initializeReceive(); }

__global__ void invalidBounds(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                              detail::DocaRcxMemoryView remote, int* result) {
  *result = handle.put(local, 0, remote, remote.bytes + 1, 1, 0);
}

__global__ void flush(detail::DocaRcxDeviceHandle handle, int* result) { *result = handle.flush(kRcxTimeoutNs); }

__global__ void send(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                     detail::DocaRcxMemoryView remote, size_t bytes, uint32_t token, int* result) {
  auto* source = reinterpret_cast<uint8_t*>(local.address + kRcxSourceOffset);
  for (size_t index = 0; index < bytes; ++index) source[index] = rcxPayloadValue(index, token);
  int status = handle.put(local, kRcxSourceOffset, remote, kRcxDestinationOffset, bytes, token);
  if (status == 0 && handle.put(local, kRcxSourceOffset, remote, kRcxDestinationOffset, bytes, token) != -EBUSY) {
    status = -EPROTO;
  }
  if (status == 0) status = handle.flush(kRcxTimeoutNs);
  if (status == 0) {
    // Reuse the source inside the GPU kernel, immediately after local completion.
    for (size_t index = 0; index < bytes; ++index) source[index] = 0xee;
  }
  *result = status;
}

__global__ void receive(detail::DocaRcxDeviceHandle handle, uint32_t token, uint64_t timeoutNs, int* result) {
  *result = handle.receive(token, timeoutNs);
}

__device__ int exerciseWindow(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView localSource,
                              detail::DocaRcxMemoryView localDestination, detail::DocaRcxMemoryView remoteSource,
                              detail::DocaRcxMemoryView remoteDestination, uint32_t total, bool sender) {
  auto* source = reinterpret_cast<uint8_t*>(localSource.address);
  auto* destination = reinterpret_cast<uint8_t*>(localDestination.address);
  int status = handle.receiveBatch(0, 0, kRcxTimeoutNs);
  if (status != -EINVAL) return -EPROTO;
  for (uint32_t first = 0; first < total; first += handle.maxOutstanding) {
    const uint32_t count = min(handle.maxOutstanding, total - first);
    const uint32_t firstToken = 0xffff0000U + first + 1;
    const uint32_t ackToken = 0x80000000U | first;
    if (sender) {
      for (uint32_t slot = 0; slot < count; ++slot) {
        const size_t offset = slot * kRcxSlotBytes;
        for (size_t index = 0; index < kRcxWindowPayloadBytes; ++index) {
          source[offset + kRcxSourceOffset + index] = rcxPayloadValue(index, firstToken + slot);
        }
        status = handle.put(localSource, offset + kRcxSourceOffset, remoteDestination, offset + kRcxDestinationOffset,
                            kRcxWindowPayloadBytes, firstToken + slot);
        if (status) return status;
      }
      if (count == handle.maxOutstanding &&
          handle.put(localSource, kRcxSourceOffset, remoteDestination, kRcxDestinationOffset, kRcxWindowPayloadBytes,
                     firstToken) != -EBUSY) {
        return -EPROTO;
      }
      status = handle.flush(kRcxTimeoutNs);
      if (status) return status;
      for (uint32_t slot = 0; slot < count; ++slot) {
        for (size_t index = 0; index < kRcxWindowPayloadBytes; ++index) {
          source[slot * kRcxSlotBytes + kRcxSourceOffset + index] = 0xee;
        }
      }
      // Local completion permits source reuse, not overwriting the peer's unread slots.
      status = handle.receive(ackToken, kRcxTimeoutNs);
      if (status) return status;
      if (doca_gpu_dev_verbs_load_relaxed_sys_global(source + kRcxAckOffset) != 0x5a) return -EBADMSG;
    } else {
      status = handle.receiveBatch(firstToken, count, kRcxTimeoutNs);
      if (status) return status;
      for (uint32_t slot = 0; slot < count; ++slot) {
        for (size_t index = 0; index < kRcxSlotBytes; ++index) {
          const bool payload = index >= kRcxDestinationOffset && index < kRcxDestinationOffset + kRcxWindowPayloadBytes;
          const auto expected = payload ? rcxPayloadValue(index - kRcxDestinationOffset, firstToken + slot) : 0xd3;
          if (doca_gpu_dev_verbs_load_relaxed_sys_global(destination + slot * kRcxSlotBytes + index) != expected) {
            return -EBADMSG;
          }
        }
      }
      source[kRcxAckOffset] = 0x5a;
      status = handle.put(localSource, kRcxAckOffset, remoteSource, kRcxAckOffset, 1, ackToken);
      if (status) return status;
      status = handle.flush(kRcxTimeoutNs);
      if (status) return status;
    }
  }
  return handle.flush(kRcxTimeoutNs);
}

__global__ void window(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView localSource,
                       detail::DocaRcxMemoryView localDestination, detail::DocaRcxMemoryView remoteSource,
                       detail::DocaRcxMemoryView remoteDestination, uint32_t total, bool sender, int* result) {
  *result = exerciseWindow(handle, localSource, localDestination, remoteSource, remoteDestination, total, sender);
}

__global__ void signal(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView localSource,
                       detail::DocaRcxMemoryView localDestination, detail::DocaRcxMemoryView remoteDestination,
                       detail::DocaRcxSignalState* state, uint64_t wireValue, uint64_t expected, bool sender,
                       bool mismatch, DocaRcxSignalTestResult* result, bool accumulation) {
  constexpr uint32_t payloadImmediate = 0x50555421;
  if (threadIdx.x == 0) {
    int status = 0;
    if (sender) {
      auto* source = reinterpret_cast<uint8_t*>(localSource.address);
      if (!mismatch) {
        for (size_t index = 0; index < kRcxWindowPayloadBytes; ++index) {
          source[kRcxSourceOffset + index] = rcxSignalPayloadValue(index, expected);
        }
        status = handle.put(localSource, kRcxSourceOffset, remoteDestination, kRcxDestinationOffset,
                            kRcxWindowPayloadBytes, payloadImmediate);
      }
      *reinterpret_cast<uint64_t*>(source + kRcxAckOffset) = wireValue;
      if (!status) {
        status = accumulation ? handle.accumulate(localSource, kRcxAckOffset, remoteDestination, kRcxAckOffset)
                              : handle.signal(localSource, kRcxAckOffset, remoteDestination, kRcxAckOffset);
      }
      if (!status) status = handle.flush(kRcxTimeoutNs);
      if (!status) {
        for (size_t index = 0; index < kRcxWindowPayloadBytes; ++index) source[kRcxSourceOffset + index] = 0xee;
        *reinterpret_cast<uint64_t*>(source + kRcxAckOffset) = 0;
      }
    } else {
      if (!mismatch) status = handle.receive(payloadImmediate, kRcxTimeoutNs);
      if (!status) {
        status = accumulation ? handle.receiveAccumulation(localDestination, kRcxAckOffset, state, kRcxTimeoutNs)
                              : handle.receiveSignal(localDestination, kRcxAckOffset, expected, state, kRcxTimeoutNs);
      }
    }
    result->owner = status;
  } else if (threadIdx.x == 32 && !sender && !mismatch) {
    int status = detail::waitDocaRcxSignal(state, expected, kRcxTimeoutNs);
    if (!status) {
      auto* destination = reinterpret_cast<uint8_t*>(localDestination.address);
      for (size_t index = 0; index < kRcxWindowPayloadBytes; ++index) {
        if (doca_gpu_dev_verbs_load_relaxed_sys_global(destination + kRcxDestinationOffset + index) !=
            rcxSignalPayloadValue(index, expected)) {
          status = -EBADMSG;
          break;
        }
      }
    }
    result->observer = status;
  }
}

__global__ void waitSignal(detail::DocaRcxSignalState* state, uint64_t expected, uint64_t timeoutNs, int* result) {
  *result = detail::waitDocaRcxSignal(state, expected, timeoutNs);
}

__global__ void concurrentAccumulation(detail::DocaRcxDeviceHandle* handles, detail::DocaRcxMemoryView localSource,
                                       detail::DocaRcxMemoryView localDestination,
                                       detail::DocaRcxMemoryView remoteDestination, detail::DocaRcxSignalState* state,
                                       bool sender, int* results) {
  if (threadIdx.x == 0 || threadIdx.x == 32) {
    const uint32_t index = threadIdx.x / 32;
    const auto handle = handles[index];
    const size_t offset = kRcxAckOffset + index * sizeof(uint64_t);
    if (sender) {
      *reinterpret_cast<uint64_t*>(localSource.address + offset) =
          index == 0 ? kRcxAccumulationDelta0 : kRcxAccumulationDelta1;
    }
    int status = 0;
    for (uint32_t iteration = 0; iteration < kRcxAccumulationRounds && !status; ++iteration) {
      if (sender) {
        status = handle.accumulate(localSource, offset, remoteDestination, offset);
        if (!status) status = handle.flush(kRcxTimeoutNs);
      } else {
        status = handle.receiveAccumulation(localDestination, offset, state, kRcxTimeoutNs);
      }
    }
    results[index] = status;
  } else if (threadIdx.x == 64 && !sender) {
    results[2] = detail::waitDocaRcxSignal(
        state, kRcxAccumulationRounds * (kRcxAccumulationDelta0 + kRcxAccumulationDelta1), kRcxTimeoutNs);
  }
}

}  // namespace

cudaError_t initializeRcxReceive(detail::DocaRcxDeviceHandle handle, int* result) {
  initialize<<<1, 1>>>(handle, result);
  return cudaGetLastError();
}

cudaError_t flushRcx(detail::DocaRcxDeviceHandle handle, int* result) {
  flush<<<1, 1>>>(handle, result);
  return cudaGetLastError();
}

cudaError_t rejectRcxBounds(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                            detail::DocaRcxMemoryView remote, int* result) {
  invalidBounds<<<1, 1>>>(handle, local, remote, result);
  return cudaGetLastError();
}

cudaError_t sendRcxPayload(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView local,
                           detail::DocaRcxMemoryView remote, size_t bytes, uint32_t token, int* result) {
  send<<<1, 1>>>(handle, local, remote, bytes, token, result);
  return cudaGetLastError();
}

cudaError_t receiveRcxPayload(detail::DocaRcxDeviceHandle handle, uint32_t token, int* result, uint64_t timeoutNs) {
  receive<<<1, 1>>>(handle, token, timeoutNs, result);
  return cudaGetLastError();
}

cudaError_t runRcxWindow(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView localSource,
                         detail::DocaRcxMemoryView localDestination, detail::DocaRcxMemoryView remoteSource,
                         detail::DocaRcxMemoryView remoteDestination, uint32_t total, bool sender, int* result) {
  window<<<1, 1>>>(handle, localSource, localDestination, remoteSource, remoteDestination, total, sender, result);
  return cudaGetLastError();
}

cudaError_t runRcxSignal(detail::DocaRcxDeviceHandle handle, detail::DocaRcxMemoryView localSource,
                         detail::DocaRcxMemoryView localDestination, detail::DocaRcxMemoryView remoteDestination,
                         detail::DocaRcxSignalState* state, uint64_t wireValue, uint64_t expected, bool sender,
                         bool mismatch, DocaRcxSignalTestResult* result, bool accumulation) {
  signal<<<1, 64>>>(handle, localSource, localDestination, remoteDestination, state, wireValue, expected, sender,
                    mismatch, result, accumulation);
  return cudaGetLastError();
}

cudaError_t waitRcxSignal(detail::DocaRcxSignalState* state, uint64_t expected, uint64_t timeoutNs, int* result) {
  waitSignal<<<1, 1>>>(state, expected, timeoutNs, result);
  return cudaGetLastError();
}

cudaError_t runRcxConcurrentAccumulation(detail::DocaRcxDeviceHandle* handles, detail::DocaRcxMemoryView localSource,
                                         detail::DocaRcxMemoryView localDestination,
                                         detail::DocaRcxMemoryView remoteDestination, detail::DocaRcxSignalState* state,
                                         bool sender, int* results) {
  concurrentAccumulation<<<1, 96>>>(handles, localSource, localDestination, remoteDestination, state, sender, results);
  return cudaGetLastError();
}

}  // namespace mscclpp::test
