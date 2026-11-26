// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_DOCA_RCX_BACKEND_HPP_
#define MSCCLPP_DOCA_RCX_BACKEND_HPP_

#include "device.hpp"
#include "doca_rcx_types.hpp"
#ifdef MSCCLPP_DEVICE_COMPILE
#include <cstdio>

#include "doca_rcx_primitives.hpp"
#endif

namespace mscclpp::detail {

struct GpuNetIoMemoryDeviceHandle {
  uint64_t addr;
  uint32_t key;
  size_t bytes;
};

struct alignas(64) DocaRcxCommand {
  uint64_t sequence;
  uint64_t target;
  uint64_t delta;
  uint32_t key;
};

constexpr uint32_t rcxCommandSlots = 64;
constexpr size_t rcxRingBytes = rcxCommandSlots * sizeof(DocaRcxCommand);
constexpr size_t rcxTransmitAck = 2 * rcxRingBytes;
constexpr size_t rcxAckStride = 128;
constexpr size_t rcxDmaScratch = rcxTransmitAck + rcxAckStride / 2;
constexpr size_t rcxReceiveAck = rcxTransmitAck + rcxAckStride;
constexpr size_t rcxAckBytes = rcxCommandSlots * rcxAckStride;
constexpr size_t rcxStateOffset = rcxReceiveAck + rcxAckBytes;

struct DocaRcxControlState {
  uint64_t transmitted = 0;
  uint64_t received = 0;
  uint64_t acknowledged = 0;
  uint64_t acknowledgmentSent = 0;
  uint64_t acknowledgmentTicket = 0;
  uint64_t commandTickets[rcxCommandSlots]{};
};
constexpr size_t rcxControlBytes = rcxStateOffset + sizeof(DocaRcxControlState);

struct GpuNetIoDeviceHandle {
  DocaRcxDeviceHandle primitive{};
  DocaRcxDeviceHandle consistency{};
  DocaRcxMemoryView localControl{};
  DocaRcxControlAddress remoteControl{};
  DocaRcxControlState* control = nullptr;
  const DocaRcxMemoryView* regions = nullptr;
  uint32_t regionCount = 0;
  static constexpr uint32_t kDefaultMaxExclusiveThreadsPerBlock = 1;

#ifdef MSCCLPP_DEVICE_COMPILE
  static constexpr uint64_t timeoutNs = 5000000000;
  static constexpr uint32_t dataImmediate = 0x44415441;
  static constexpr uint32_t commandImmediate = 0x434d4400;
  static constexpr uint32_t acknowledgmentImmediate = 0x41434b00;

  MSCCLPP_DEVICE_INLINE void check(int status, const char* operation = "operation") const {
    if (status) {
      if (primitive.progress) primitive.progress->error = status;
      printf("DocaRcx GPU backend error: %d at %s tx_commands=%llu rx_commands=%llu acknowledged=%llu\n", status,
             operation, static_cast<unsigned long long>(control ? control->transmitted : 0),
             static_cast<unsigned long long>(control ? control->received : 0),
             static_cast<unsigned long long>(control ? control->acknowledged : 0));
      __trap();
    }
  }

  MSCCLPP_DEVICE_INLINE void pump() const {
    check(!primitive.qp || !primitive.progress || !consistency.qp || !consistency.progress || !control ||
                  !primitive.maxOutstanding || !localControl.address
              ? -EINVAL
              : primitive.progress->error);
    for (uint32_t i = 0; i < primitive.maxOutstanding; ++i) {
      const int status = primitive.pollSend();
      if (status == -EBUSY) break;
      check(status, "send completion");
    }
    for (uint32_t i = 0; i < primitive.qp->rq_wqe_num; ++i) {
      uint32_t immediate = 0;
      const int status = primitive.pollReceive(&immediate);
      if (status == -EBUSY) break;
      check(status, "receive completion");
      check(doca_rcx::completeReceiveDma(consistency, localControl, rcxDmaScratch, timeoutNs),
            "receive DMA consistency");
      if (immediate == dataImmediate) continue;
      if ((immediate & ~(rcxCommandSlots - 1)) == acknowledgmentImmediate) {
        const uint32_t slot = immediate & (rcxCommandSlots - 1);
        const auto acknowledgment = doca_rcx::loadDmaWord(
            reinterpret_cast<const uint64_t*>(localControl.address + rcxReceiveAck + slot * rcxAckStride));
        if (acknowledgment % rcxCommandSlots != slot || acknowledgment < control->acknowledged ||
            acknowledgment > control->transmitted) {
          printf("DocaRcx observed acknowledgment=%llu\n", static_cast<unsigned long long>(acknowledgment));
          check(-EPROTO, "acknowledgment");
        }
        control->acknowledged = acknowledgment;
        continue;
      }
      check(control->received == UINT64_MAX ? -EOVERFLOW : 0);
      const uint32_t slot = static_cast<uint32_t>(control->received % rcxCommandSlots);
      if (immediate != (commandImmediate | slot)) {
        printf("DocaRcx immediate=%x expected=%x\n", immediate, commandImmediate | slot);
        check(-EPROTO, "command notification");
      }
      auto* command = reinterpret_cast<DocaRcxCommand*>(localControl.address + rcxRingBytes) + slot;
      const uint64_t sequence = doca_rcx::loadDmaWord(&command->sequence);
      const uint64_t address = doca_rcx::loadDmaWord(&command->target);
      const uint64_t delta = doca_rcx::loadDmaWord(&command->delta);
      const uint32_t key = doca_rcx::loadDmaWord(&command->key);
      if (sequence != control->received + 1 || address % sizeof(uint64_t)) {
        printf("DocaRcx command sequence=%llu target=%llx\n", static_cast<unsigned long long>(sequence),
               static_cast<unsigned long long>(address));
        check(-EPROTO, "command contents");
      }
      bool allowed = false;
      for (uint32_t region = 0; region < regionCount; ++region) {
        const auto view = regions[region];
        if (view.rkey == key && address >= view.address && doca_rcx::containsWord(view, address - view.address)) {
          allowed = true;
          break;
        }
      }
      check(!allowed ? -EACCES : 0);
      // Public signed additions preserve the native modulo-2^64 semantics using only a local GPU atomic.
      cuda::atomic_ref<uint64_t, cuda::thread_scope_system> target(*reinterpret_cast<uint64_t*>(address));
      target.fetch_add(delta, cuda::memory_order_release);
      control->received = sequence;
    }
    if (control->received > control->acknowledgmentSent &&
        primitive.progress->completed >= control->acknowledgmentTicket) {
      auto* staging = reinterpret_cast<uint64_t*>(localControl.address + rcxTransmitAck);
      *staging = control->received;
      // Advancing by a full ring requires the peer to have consumed the older acknowledgment for credit.
      const uint32_t slot = static_cast<uint32_t>(control->received % rcxCommandSlots);
      const int status = primitive.put(localControl, rcxTransmitAck, remoteControl.acknowledgments, slot * rcxAckStride,
                                       sizeof(uint64_t), acknowledgmentImmediate | slot);
      if (status != -EBUSY) {
        check(status);
        control->acknowledgmentSent = control->received;
        control->acknowledgmentTicket = primitive.progress->posted;
      }
    }
  }

  MSCCLPP_DEVICE_INLINE void waitSemaphore(uint64_t* inbound, uint64_t* expected, int64_t maxSpinCount) const {
    check(!inbound || !expected || !primitive.progress || !control ? -EINVAL : 0);
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> expectedValue(*expected);
    const uint64_t previous = expectedValue.fetch_add(1, cuda::memory_order_relaxed);
    check(previous == UINT64_MAX ? -EOVERFLOW : 0);
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> value(*inbound);
    const uint64_t start = doca_rcx::timeNs();
    uint64_t spins = 0;
    while (value.load(cuda::memory_order_acquire) < previous + 1) {
      pump();
      check(doca_rcx::timeNs() - start >= timeoutNs ||
                    (maxSpinCount >= 0 && spins++ >= static_cast<uint64_t>(maxSpinCount))
                ? -ETIMEDOUT
                : 0);
      __nanosleep(64);
    }
  }

  template <auto Mode, uint32_t MaxExclusiveThreadsPerBlock = kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void put(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                 const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size,
                                 [[maybe_unused]] int slotIdx = -1) const {
    check(static_cast<unsigned>(Mode) != 0 ? -ENOTSUP : 0);
    DocaRcxMemoryView source{src.addr, src.bytes, src.key, 0};
    DocaRcxMemoryView destination{dst.addr, dst.bytes, 0, dst.key};
    check(!doca_rcx::contains(source, srcOffset, size) || !doca_rcx::contains(destination, dstOffset, size) ? -EINVAL
                                                                                                            : 0);
    while (size) {
      const size_t chunk = size < DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE ? size : DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE;
      const uint64_t start = doca_rcx::timeNs();
      for (;;) {
        pump();
        const int status = primitive.put(source, srcOffset, destination, dstOffset, chunk, dataImmediate);
        if (status != -EBUSY) {
          check(status);
          break;
        }
        check(doca_rcx::timeNs() - start >= timeoutNs ? -ETIMEDOUT : 0);
        __nanosleep(64);
      }
      size -= chunk;
      srcOffset += chunk;
      dstOffset += chunk;
    }
  }

  template <auto Mode, uint32_t MaxExclusiveThreadsPerBlock = kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void accumulate(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset, int64_t value,
                                        [[maybe_unused]] int slotIdx = -1) const {
    check(static_cast<unsigned>(Mode) != 0 ? -ENOTSUP : 0);
    check(!doca_rcx::containsWord({dst.addr, dst.bytes, 0, dst.key}, dstOffset) ? -EINVAL : 0);
    check(!control ? -EINVAL : (control->transmitted == UINT64_MAX ? -EOVERFLOW : 0));
    const uint32_t slot = static_cast<uint32_t>(control->transmitted % rcxCommandSlots);
    const uint64_t start = doca_rcx::timeNs();
    do {
      pump();
      check(doca_rcx::timeNs() - start >= timeoutNs ? -ETIMEDOUT : 0);
    } while (control->transmitted - control->acknowledged >= rcxCommandSlots ||
             primitive.progress->completed < control->commandTickets[slot]);
    auto* command = reinterpret_cast<DocaRcxCommand*>(localControl.address) + slot;
    command->sequence = control->transmitted + 1;
    command->target = dst.addr + dstOffset;
    command->key = dst.key;
    command->delta = static_cast<uint64_t>(value);
    for (;;) {
      const int status = primitive.put(localControl, slot * sizeof(DocaRcxCommand), remoteControl.commands,
                                       slot * sizeof(DocaRcxCommand), sizeof(DocaRcxCommand), commandImmediate | slot);
      if (status != -EBUSY) {
        check(status);
        break;
      }
      pump();
      check(doca_rcx::timeNs() - start >= timeoutNs ? -ETIMEDOUT : 0);
      __nanosleep(64);
    }
    control->commandTickets[slot] = primitive.progress->posted;
    ++control->transmitted;
  }

  template <auto Mode, uint32_t MaxExclusiveThreadsPerBlock = kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithAccumulate(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                               const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size,
                                               const GpuNetIoMemoryDeviceHandle& acc, uint64_t accOffset, int64_t value,
                                               int slotIdx = -1) const {
    put<Mode, MaxExclusiveThreadsPerBlock>(dst, dstOffset, src, srcOffset, size, slotIdx);
    accumulate<Mode, MaxExclusiveThreadsPerBlock>(acc, accOffset, value, slotIdx);
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void flush(int64_t maxSpinCount = 1000000) const {
    check(static_cast<unsigned>(Mode) != 0 ? -ENOTSUP : 0);
    const uint64_t start = doca_rcx::timeNs();
    uint64_t spins = 0;
    for (;;) {
      pump();
      if (primitive.progress->completed == primitive.progress->posted &&
          control->acknowledged == control->transmitted && control->acknowledgmentSent == control->received)
        return;
      check(doca_rcx::timeNs() - start >= timeoutNs ||
                    (maxSpinCount >= 0 && spins++ >= static_cast<uint64_t>(maxSpinCount))
                ? -ETIMEDOUT
                : 0);
      __nanosleep(64);
    }
  }
#endif
};

}  // namespace mscclpp::detail

namespace mscclpp {
/// Logical GPU registration descriptor for the SDK-only Device backend; keys are in host byte order.
using DeviceMemoryHandle = detail::GpuNetIoMemoryDeviceHandle;
/// Exclusive-owner SDK-only Device backend handle. Its connection and registrations must remain alive.
using DeviceBackendHandle = detail::GpuNetIoDeviceHandle;
}  // namespace mscclpp

#endif  // MSCCLPP_DOCA_RCX_BACKEND_HPP_
