// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_PORT_CHANNEL_DEVICE_HPP_
#define MSCCLPP_PORT_CHANNEL_DEVICE_HPP_

#include <type_traits>
#include <utility>

#include "fifo_device.hpp"
#include "gpunetio_device.hpp"
#include "gpunetio_immediate_device.hpp"
#include "packet_device.hpp"
#include "semaphore_device.hpp"

namespace mscclpp {

/// Backend that services a PortChannel's device-side operations.
enum class PortChannelBackend : uint8_t {
  Host = 0,            ///< The device pushes triggers to a FIFO that a host proxy thread consumes.
  Device = 1,          ///< The device posts RDMA work requests to the connection's queue pair directly.
  DeviceNoAtomic = 2,  ///< SDK GPU-initiated WRITE_WITH_IMM with a single exclusive owner per QP.
};

/// Numeric ID of Semaphore. ProxyService has an internal array indexed by these handles mapping to the
/// actual semaphores.
using SemaphoreId = uint32_t;

/// Numeric ID of RegisteredMemory. ProxyService has an internal array indexed by these handles mapping to the
/// actual.
using MemoryId = uint32_t;

namespace detail {
#if defined(MSCCLPP_DEVICE_COMPILE)
/// Wait until the proxy has processed and drained the TriggerFlush at FIFO position `fifoPos`.
/// The proxy publishes `flushDonePos = latestCompletedPos + 1` when the CQ drains, so the
/// wait condition `flushDonePos > fifoPos` is satisfied exactly when our own request has
/// been completed. Using the FIFO push position as the wait target couples the wait to the
/// FIFO order, avoiding races when multiple GPU threads concurrently flush the same channel.
MSCCLPP_DEVICE_INLINE void waitFlush(uint64_t* flushDonePos, uint64_t fifoPos, [[maybe_unused]] int64_t maxSpinCount) {
  POLL_MAYBE_JAILBREAK((atomicLoad<uint64_t, scopeSystem>(flushDonePos, memoryOrderAcquire) <= fifoPos), maxSpinCount);
}
#endif  // defined(MSCCLPP_DEVICE_COMPILE)
}  // namespace detail

/// Non-owning GPU handle of a BasePortChannel. Backend is the only type specialization axis.
template <PortChannelBackend Backend = PortChannelBackend::Host>
struct BasePortChannelDeviceHandle;

/// Host-backend specialization of BasePortChannelDeviceHandle.
/// Posting and flush methods only support Concurrency::Device, enforced at compile time.
template <>
struct BasePortChannelDeviceHandle<PortChannelBackend::Host> {
  /// Scope of concurrent callers posting and flushing through a PortChannel.
  enum class Concurrency : uint8_t {
    /// Only one thread accesses the queue pair at a time; the caller serializes access.
    Exclusive = 0,
    /// Concurrent callers are confined to one thread block.
    Block = 1,
    /// Concurrent callers may run across the device.
    Device = 2,
  };

  SemaphoreId semaphoreId_;

  Host2DeviceSemaphoreDeviceHandle semaphore_;

  // this is a concurrent fifo which is multiple threads from the device
  // can produce for and the sole proxy thread consumes it.
  FifoDeviceHandle fifo_;

  // One past the highest FIFO position with a completed flush on this connection.
  // Host-pinned: proxy writes after CQ drain, GPU reads in waitFlush().
  uint64_t* flushDonePos_;

  MSCCLPP_HOST_DEVICE_INLINE constexpr BasePortChannelDeviceHandle() noexcept
      : semaphoreId_(0), semaphore_(), fifo_(), flushDonePos_(nullptr) {}

  MSCCLPP_HOST_DEVICE_INLINE BasePortChannelDeviceHandle(SemaphoreId semaphoreId,
                                                         Host2DeviceSemaphoreDeviceHandle semaphore,
                                                         FifoDeviceHandle fifo, uint64_t* flushDonePos)
      : semaphoreId_(semaphoreId), semaphore_(semaphore), fifo_(fifo), flushDonePos_(flushDonePos) {}

#if defined(MSCCLPP_DEVICE_COMPILE)
  /// Push a TriggerPut to the FIFO.
  /// @param dstId The ID of destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcId The ID of source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void put(MemoryId dstId, uint64_t dstOffset, MemoryId srcId, uint64_t srcOffset,
                                 uint64_t size) {
    static_assert(Mode == Concurrency::Device, "Host-backed PortChannel only supports Concurrency::Device");
    fifo_.push({TriggerPut, dstId, dstOffset, srcId, srcOffset, size, semaphoreId_});
  }

  /// Push a TriggerPut to the FIFO.
  /// @param dstId The ID of destination memory region.
  /// @param srcId The ID of source memory region.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void put(MemoryId dstId, MemoryId srcId, uint64_t offset, uint64_t size) {
    put<Mode>(dstId, offset, srcId, offset, size);
  }

  /// Push a TriggerSignal to the FIFO.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void signal() {
    static_assert(Mode == Concurrency::Device, "Host-backed PortChannel only supports Concurrency::Device");
    fifo_.push({TriggerSignal, 0, 0, 0, 0, 0, semaphoreId_});
  }

  /// Push a TriggerPutWithSignal to the FIFO.
  /// @param dstId The ID of destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcId The ID of source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void putWithSignal(MemoryId dstId, uint64_t dstOffset, MemoryId srcId, uint64_t srcOffset,
                                           uint64_t size) {
    static_assert(Mode == Concurrency::Device, "Host-backed PortChannel only supports Concurrency::Device");
    fifo_.push({TriggerPutWithSignal, dstId, dstOffset, srcId, srcOffset, size, semaphoreId_});
  }

  /// Push a TriggerPutWithSignal to the FIFO.
  /// @param dstId The ID of destination memory region.
  /// @param srcId The ID of source memory region.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void putWithSignal(MemoryId dstId, MemoryId srcId, uint64_t offset, uint64_t size) {
    putWithSignal<Mode>(dstId, offset, srcId, offset, size);
  }

  /// Push a TriggerPutWithSignalAndFlush to the FIFO.
  /// @param dstId The ID of destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcId The ID of source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  /// @param maxSpinCount The maximum number of spin counts before asserting. Never assert if negative.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(MemoryId dstId, uint64_t dstOffset, MemoryId srcId,
                                                   uint64_t srcOffset, uint64_t size, int64_t maxSpinCount = 1000000) {
    static_assert(Mode == Concurrency::Device, "Host-backed PortChannel only supports Concurrency::Device");
    uint64_t pos = fifo_.push({TriggerPutWithSignalAndFlush, dstId, dstOffset, srcId, srcOffset, size, semaphoreId_});
    detail::waitFlush(flushDonePos_, pos, maxSpinCount);
  }

  /// Push a TriggerPutWithSignalAndFlush to the FIFO.
  /// @param dstId The ID of destination memory region.
  /// @param srcId The ID of source memory region.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  /// @param maxSpinCount The maximum number of spin counts before asserting. Never assert if negative.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(MemoryId dstId, MemoryId srcId, uint64_t offset, uint64_t size,
                                                   int64_t maxSpinCount = 1000000) {
    putWithSignalAndFlush<Mode>(dstId, offset, srcId, offset, size, maxSpinCount);
  }

  /// Push a TriggerFlush to the FIFO.
  /// @param maxSpinCount The maximum number of spin counts before asserting. Never assert if negative.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void flush(int64_t maxSpinCount = 1000000) {
    static_assert(Mode == Concurrency::Device, "Host-backed PortChannel only supports Concurrency::Device");
    uint64_t pos = fifo_.push({TriggerFlush, 0, 0, 0, 0, 0, semaphoreId_});
    detail::waitFlush(flushDonePos_, pos, maxSpinCount);
  }

  /// Push an accumulate trigger to the FIFO: add a 64-bit value to remote memory.
  /// Connection::accumulate() documents how many concurrent writers each transport allows.
  /// @param dstId The ID of destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param value The 64-bit signed value to add.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void accumulate(MemoryId dstId, uint64_t dstOffset, int64_t value) {
    static_assert(Mode == Concurrency::Device, "Host-backed PortChannel only supports Concurrency::Device");
    // The operand occupies fst, spanning the low size and high srcOffset fields.
    uint64_t operand = static_cast<uint64_t>(value);
    ProxyTrigger trigger(TriggerAccumulate, dstId, dstOffset, /*srcId=*/0, operand >> TriggerBitsSize,
                         static_cast<uint32_t>(operand), semaphoreId_);
    fifo_.push(trigger);
  }

  /// Check if the port channel has been signaled.
  /// @return true if the port channel has been signaled.
  MSCCLPP_DEVICE_INLINE bool poll() { return semaphore_.poll(); }

  /// Wait for the port channel to be signaled.
  /// @param maxSpinCount The maximum number of spin counts before asserting. Never assert if negative.
  MSCCLPP_DEVICE_INLINE void wait(int64_t maxSpinCount = 10000000) { semaphore_.wait(maxSpinCount); }

#endif  // defined(MSCCLPP_DEVICE_COMPILE)
};

/// Device-backend specialization of BasePortChannelDeviceHandle.
template <>
struct BasePortChannelDeviceHandle<PortChannelBackend::Device> {
  /// Scope of concurrent callers posting and flushing through a PortChannel.
  using Concurrency = BasePortChannelDeviceHandle<PortChannelBackend::Host>::Concurrency;

  PortDevice2DeviceSemaphoreDeviceHandle semaphore_;

  DeviceBackendHandle device_;

  MSCCLPP_HOST_DEVICE_INLINE constexpr BasePortChannelDeviceHandle() noexcept : semaphore_(), device_() {}

  MSCCLPP_HOST_DEVICE_INLINE BasePortChannelDeviceHandle(PortDevice2DeviceSemaphoreDeviceHandle semaphore,
                                                         DeviceBackendHandle device)
      : semaphore_(semaphore), device_(device) {}

#if defined(MSCCLPP_DEVICE_COMPILE)
  /// Put data to the destination memory region via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dst The destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param src The source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void put(const DeviceMemoryHandle& dst, uint64_t dstOffset, const DeviceMemoryHandle& src,
                                 uint64_t srcOffset, uint64_t size, int slotIdx = -1) {
    device_.put<Mode, MaxExclusiveThreadsPerBlock>(dst, dstOffset, src, srcOffset, size, slotIdx);
  }

  /// Put data to the destination memory region via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dst The destination memory region.
  /// @param src The source memory region.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void put(const DeviceMemoryHandle& dst, const DeviceMemoryHandle& src, uint64_t offset,
                                 uint64_t size, int slotIdx = -1) {
    put<Mode, MaxExclusiveThreadsPerBlock>(dst, offset, src, offset, size, slotIdx);
  }

  /// Signal the remote peer via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void signal(int slotIdx = -1) {
    device_.accumulate<Mode, MaxExclusiveThreadsPerBlock>(semaphore_.remoteInboundToken, 0, 1, slotIdx);
  }

  /// Put data to the destination memory region and signal the remote peer via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dst The destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param src The source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithSignal(const DeviceMemoryHandle& dst, uint64_t dstOffset,
                                           const DeviceMemoryHandle& src, uint64_t srcOffset, uint64_t size,
                                           int slotIdx = -1) {
    device_.putWithAccumulate<Mode, MaxExclusiveThreadsPerBlock>(dst, dstOffset, src, srcOffset, size,
                                                                 semaphore_.remoteInboundToken, 0, 1, slotIdx);
  }

  /// Put data to the destination memory region and signal the remote peer via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dst The destination memory region.
  /// @param src The source memory region.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithSignal(const DeviceMemoryHandle& dst, const DeviceMemoryHandle& src,
                                           uint64_t offset, uint64_t size, int slotIdx = -1) {
    putWithSignal<Mode, MaxExclusiveThreadsPerBlock>(dst, offset, src, offset, size, slotIdx);
  }

  /// Put data to the destination memory region, signal the remote peer, and flush via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dst The destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param src The source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  /// @param maxSpinCount The maximum number of spin counts before asserting. Never assert if negative.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(const DeviceMemoryHandle& dst, uint64_t dstOffset,
                                                   const DeviceMemoryHandle& src, uint64_t srcOffset, uint64_t size,
                                                   int64_t maxSpinCount = 1000000, int slotIdx = -1) {
    putWithSignal<Mode, MaxExclusiveThreadsPerBlock>(dst, dstOffset, src, srcOffset, size, slotIdx);
    flush<Mode>(maxSpinCount);
  }

  /// Put data to the destination memory region, signal the remote peer, and flush via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dst The destination memory region.
  /// @param src The source memory region.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  /// @param maxSpinCount The maximum number of spin counts before asserting. Never assert if negative.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(const DeviceMemoryHandle& dst, const DeviceMemoryHandle& src,
                                                   uint64_t offset, uint64_t size, int64_t maxSpinCount = 1000000,
                                                   int slotIdx = -1) {
    putWithSignalAndFlush<Mode, MaxExclusiveThreadsPerBlock>(dst, offset, src, offset, size, maxSpinCount, slotIdx);
  }

  /// Flush pending operations on the channel via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @param maxSpinCount The maximum number of spin counts before asserting. Never assert if negative.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void flush(int64_t maxSpinCount = 1000000) {
    device_.flush<Mode>(maxSpinCount);
  }

  /// Atomically add a 64-bit value to remote memory via the device backend. Observing the new value publishes the
  /// earlier puts on this channel.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dst The destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param value The 64-bit signed value to add.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void accumulate(const DeviceMemoryHandle& dst, uint64_t dstOffset, int64_t value,
                                        int slotIdx = -1) {
    device_.accumulate<Mode, MaxExclusiveThreadsPerBlock>(dst, dstOffset, value, slotIdx);
  }

  /// Put data to the destination memory region, then atomically add a 64-bit value to remote memory. Observing the
  /// new value publishes the put.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dst The destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param src The source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  /// @param acc The memory region of the accumulated word.
  /// @param accOffset The offset of the accumulated word in `acc`.
  /// @param value The 64-bit signed value to add.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithAccumulate(const DeviceMemoryHandle& dst, uint64_t dstOffset,
                                               const DeviceMemoryHandle& src, uint64_t srcOffset, uint64_t size,
                                               const DeviceMemoryHandle& acc, uint64_t accOffset, int64_t value,
                                               int slotIdx = -1) {
    device_.putWithAccumulate<Mode, MaxExclusiveThreadsPerBlock>(dst, dstOffset, src, srcOffset, size, acc, accOffset,
                                                                 value, slotIdx);
  }

  /// Check if the port channel has been signaled.
  /// @return true if the port channel has been signaled.
  MSCCLPP_DEVICE_INLINE bool poll() { return semaphore_.poll(); }

  /// Wait for the port channel to be signaled.
  /// @param maxSpinCount The maximum number of spin counts before asserting. Never assert if negative.
  MSCCLPP_DEVICE_INLINE void wait(int64_t maxSpinCount = 10000000) { semaphore_.wait(maxSpinCount); }

#endif  // defined(MSCCLPP_DEVICE_COMPILE)
};

/// Non-owning GPU handle of a PortChannel with bound source/destination regions.
template <PortChannelBackend Backend = PortChannelBackend::Host>
struct PortChannelDeviceHandle;

/// Host-backend specialization of PortChannelDeviceHandle.
/// Posting and flush methods only support Concurrency::Device, enforced at compile time.
template <>
struct PortChannelDeviceHandle<PortChannelBackend::Host>
    : public BasePortChannelDeviceHandle<PortChannelBackend::Host> {
  MemoryId dst_;
  MemoryId src_;

  MSCCLPP_HOST_DEVICE_INLINE constexpr PortChannelDeviceHandle() noexcept
      : BasePortChannelDeviceHandle<PortChannelBackend::Host>(), dst_(0), src_(0) {}

  MSCCLPP_HOST_DEVICE_INLINE PortChannelDeviceHandle(SemaphoreId semaphoreId,
                                                     Host2DeviceSemaphoreDeviceHandle semaphore, FifoDeviceHandle fifo,
                                                     MemoryId dst, MemoryId src, uint64_t* flushDonePos)
      : BasePortChannelDeviceHandle<PortChannelBackend::Host>(semaphoreId, semaphore, fifo, flushDonePos),
        dst_(dst),
        src_(src) {}

#if defined(MSCCLPP_DEVICE_COMPILE)
  /// Push a TriggerPut to the FIFO.
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void put(uint64_t dstOffset, uint64_t srcOffset, uint64_t size) {
    BasePortChannelDeviceHandle<PortChannelBackend::Host>::put<Mode>(dst_, dstOffset, src_, srcOffset, size);
  }

  /// Push a TriggerPut to the FIFO.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void put(uint64_t offset, uint64_t size) {
    put<Mode>(offset, offset, size);
  }

  /// Push a TriggerPutWithSignal to the FIFO.
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void putWithSignal(uint64_t dstOffset, uint64_t srcOffset, uint64_t size) {
    BasePortChannelDeviceHandle<PortChannelBackend::Host>::putWithSignal<Mode>(dst_, dstOffset, src_, srcOffset, size);
  }

  /// Push a TriggerPutWithSignal to the FIFO.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void putWithSignal(uint64_t offset, uint64_t size) {
    putWithSignal<Mode>(offset, offset, size);
  }

  /// Push a TriggerPutWithSignalAndFlush to the FIFO.
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  /// @param maxSpinCount The maximum number of spin counts before asserting. Never assert if negative.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                                   int64_t maxSpinCount = 1000000) {
    BasePortChannelDeviceHandle<PortChannelBackend::Host>::putWithSignalAndFlush<Mode>(dst_, dstOffset, src_, srcOffset,
                                                                                       size, maxSpinCount);
  }

  /// Push a TriggerPutWithSignalAndFlush to the FIFO.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(uint64_t offset, uint64_t size) {
    putWithSignalAndFlush<Mode>(offset, offset, size);
  }

  /// Push an accumulate trigger to the FIFO: add a 64-bit value to the destination memory.
  /// See Connection::accumulate() for transport support.
  /// @param dstOffset The offset into the destination memory region.
  /// @param value The 64-bit signed value to add.
  template <Concurrency Mode = Concurrency::Device>
  MSCCLPP_DEVICE_INLINE void accumulate(uint64_t dstOffset, int64_t value) {
    BasePortChannelDeviceHandle<PortChannelBackend::Host>::accumulate<Mode>(dst_, dstOffset, value);
  }
#endif  // defined(MSCCLPP_DEVICE_COMPILE)
};

/// Device-backend specialization of PortChannelDeviceHandle.
template <>
struct PortChannelDeviceHandle<PortChannelBackend::Device>
    : public BasePortChannelDeviceHandle<PortChannelBackend::Device> {
  /// Scope of concurrent callers accessing this channel's queue pair.
  using Concurrency = BasePortChannelDeviceHandle<PortChannelBackend::Device>::Concurrency;

  DeviceMemoryHandle dstMemory_;
  DeviceMemoryHandle srcMemory_;

  MSCCLPP_HOST_DEVICE_INLINE constexpr PortChannelDeviceHandle() noexcept
      : BasePortChannelDeviceHandle<PortChannelBackend::Device>(), dstMemory_(), srcMemory_() {}

  MSCCLPP_HOST_DEVICE_INLINE PortChannelDeviceHandle(PortDevice2DeviceSemaphoreDeviceHandle semaphore,
                                                     DeviceBackendHandle device, DeviceMemoryHandle dstMemory,
                                                     DeviceMemoryHandle srcMemory)
      : BasePortChannelDeviceHandle<PortChannelBackend::Device>(semaphore, device),
        dstMemory_(dstMemory),
        srcMemory_(srcMemory) {}

#if defined(MSCCLPP_DEVICE_COMPILE)
  /// Put data to the destination memory region via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void put(uint64_t dstOffset, uint64_t srcOffset, uint64_t size, int slotIdx = -1) {
    BasePortChannelDeviceHandle<PortChannelBackend::Device>::put<Mode, MaxExclusiveThreadsPerBlock>(
        dstMemory_, dstOffset, srcMemory_, srcOffset, size, slotIdx);
  }

  /// Put data to the destination memory region via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void put(uint64_t offset, uint64_t size) {
    put<Mode, MaxExclusiveThreadsPerBlock>(offset, offset, size);
  }

  /// Put data to the destination memory region and signal the remote peer via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithSignal(uint64_t dstOffset, uint64_t srcOffset, uint64_t size, int slotIdx = -1) {
    BasePortChannelDeviceHandle<PortChannelBackend::Device>::putWithSignal<Mode, MaxExclusiveThreadsPerBlock>(
        dstMemory_, dstOffset, srcMemory_, srcOffset, size, slotIdx);
  }

  /// Put data to the destination memory region and signal the remote peer via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithSignal(uint64_t offset, uint64_t size) {
    putWithSignal<Mode, MaxExclusiveThreadsPerBlock>(offset, offset, size);
  }

  /// Put data to the destination memory region, signal the remote peer, and flush via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  /// @param maxSpinCount The maximum number of spin counts before asserting. Never assert if negative.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                                   int64_t maxSpinCount = 1000000, int slotIdx = -1) {
    BasePortChannelDeviceHandle<PortChannelBackend::Device>::putWithSignalAndFlush<Mode, MaxExclusiveThreadsPerBlock>(
        dstMemory_, dstOffset, srcMemory_, srcOffset, size, maxSpinCount, slotIdx);
  }

  /// Put data to the destination memory region, signal the remote peer, and flush via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(uint64_t offset, uint64_t size) {
    putWithSignalAndFlush<Mode, MaxExclusiveThreadsPerBlock>(offset, offset, size);
  }

  /// Atomically add a 64-bit value to the destination memory via the device backend.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dstOffset The offset into the destination memory region.
  /// @param value The 64-bit signed value to add.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void accumulate(uint64_t dstOffset, int64_t value, int slotIdx = -1) {
    BasePortChannelDeviceHandle<PortChannelBackend::Device>::accumulate<Mode, MaxExclusiveThreadsPerBlock>(
        dstMemory_, dstOffset, value, slotIdx);
  }

  /// Put data to the destination memory region, then atomically add a 64-bit value to the destination memory.
  /// Observing the new value publishes the put.
  /// @tparam Mode Caller concurrency scope.
  /// @tparam MaxExclusiveThreadsPerBlock Maximum number of threads per block concurrently posting in
  /// Concurrency::Exclusive mode (0 disables fast-path staging).
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer.
  /// @param accOffset The offset of the accumulated word in the destination memory region.
  /// @param value The 64-bit signed value to add.
  /// @param slotIdx Per-block exclusive-thread slot index, or -1 for the linear thread index. Out-of-range indices use
  /// doorbells.
  template <Concurrency Mode = Concurrency::Device,
            uint32_t MaxExclusiveThreadsPerBlock = DeviceBackendHandle::kDefaultMaxExclusiveThreadsPerBlock>
  MSCCLPP_DEVICE_INLINE void putWithAccumulate(uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                               uint64_t accOffset, int64_t value, int slotIdx = -1) {
    BasePortChannelDeviceHandle<PortChannelBackend::Device>::putWithAccumulate<Mode, MaxExclusiveThreadsPerBlock>(
        dstMemory_, dstOffset, srcMemory_, srcOffset, size, dstMemory_, accOffset, value, slotIdx);
  }
#endif  // defined(MSCCLPP_DEVICE_COMPILE)
};

struct BasePortChannel;

namespace detail {
template <typename Handle>
MSCCLPP_HOST_DEVICE_INLINE GpuNetIoImmediateDeviceHandle& immediateHandle(Handle& handle);
template <typename Handle>
MSCCLPP_HOST_DEVICE_INLINE const GpuNetIoImmediateDeviceHandle& immediateHandle(const Handle& handle);

#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE void packetFenceAcquireSys() {
#if defined(MSCCLPP_DEVICE_CUDA)
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.acquire.sys;" ::: "memory");
#else
  asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
#else
  __threadfence_system();
  asm volatile("" ::: "memory");
#endif
}

template <typename PacketType>
MSCCLPP_DEVICE_INLINE uint64_t packetWireBytes(uint64_t originBytes) {
  static_assert(std::is_same<PacketType, LL16Packet>::value || std::is_same<PacketType, LL8Packet>::value,
                "Unsupported packet type");
  constexpr uint64_t kPayloadBytes = sizeof(typename PacketType::Payload);
  const uint64_t numPackets = originBytes == 0 ? 1ULL : ((originBytes - 1ULL) / kPayloadBytes) + 1ULL;
  immediateRequire(numPackets <= UINT64_MAX / sizeof(PacketType), "Packet transfer size overflow");
  return numPackets * sizeof(PacketType);
}

MSCCLPP_DEVICE_INLINE bool allActiveBelow(uint64_t p, uint64_t limit) {
#if defined(MSCCLPP_DEVICE_CUDA)
  return __all_sync(__activemask(), p < limit);
#else
  return p < limit;
#endif
}

MSCCLPP_DEVICE_INLINE void storeLl16PacketRelaxed(LL16Packet* dst, uint32_t v1, uint32_t v2, uint32_t flag) {
#if defined(MSCCLPP_DEVICE_CUDA)
  asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(dst), "r"(v1), "r"(flag), "r"(v2), "r"(flag)
               : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = make_uint4(v1, flag, v2, flag);
#endif
}

MSCCLPP_DEVICE_INLINE void storeLl8PacketRelaxed(LL8Packet* dst, uint32_t v, uint32_t flag) {
  *reinterpret_cast<uint2*>(dst) = make_uint2(v, flag);
}

template <typename PacketType>
MSCCLPP_DEVICE_INLINE void packPortPackets(PacketType* dstPkts, const void* originPtr, uint64_t originBytes,
                                           uint32_t workerId, uint32_t numWorkers, uint32_t flag) {
  static_assert(std::is_same<PacketType, LL16Packet>::value || std::is_same<PacketType, LL8Packet>::value,
                "Unsupported packet type");
  if constexpr (std::is_same<PacketType, LL16Packet>::value) {
    if (originBytes == 0) {
      if (workerId == 0) storeLl16PacketRelaxed(&dstPkts[0], 0U, 0U, flag);
      return;
    }
    const uint8_t* srcBytes = reinterpret_cast<const uint8_t*>(originPtr);
    const uint64_t fullPackets = originBytes >> 3;
    const bool aligned8 = (reinterpret_cast<uintptr_t>(srcBytes) & 7ULL) == 0;
    if (aligned8) {
      const uint2* srcU2 = reinterpret_cast<const uint2*>(srcBytes);
      const uint64_t stride = numWorkers;
      const uint64_t stride4 = stride * 4ULL;
      const uint64_t unrollLimit = fullPackets > stride * 3ULL ? fullPackets - stride * 3ULL : 0ULL;
      uint64_t p = workerId;
      for (; allActiveBelow(p, unrollLimit); p += stride4) {
        const uint2 v0 = srcU2[p];
        const uint2 v1 = srcU2[p + stride];
        const uint2 v2 = srcU2[p + stride * 2ULL];
        const uint2 v3 = srcU2[p + stride * 3ULL];
        storeLl16PacketRelaxed(&dstPkts[p], v0.x, v0.y, flag);
        storeLl16PacketRelaxed(&dstPkts[p + stride], v1.x, v1.y, flag);
        storeLl16PacketRelaxed(&dstPkts[p + stride * 2ULL], v2.x, v2.y, flag);
        storeLl16PacketRelaxed(&dstPkts[p + stride * 3ULL], v3.x, v3.y, flag);
      }
      for (; p < fullPackets; p += stride) {
        const uint2 val = srcU2[p];
        storeLl16PacketRelaxed(&dstPkts[p], val.x, val.y, flag);
      }
    } else if ((reinterpret_cast<uintptr_t>(srcBytes) & 3ULL) == 0) {
      const uint32_t* srcU32 = reinterpret_cast<const uint32_t*>(srcBytes);
      for (uint64_t p = workerId; p < fullPackets; p += numWorkers) {
        storeLl16PacketRelaxed(&dstPkts[p], srcU32[p * 2ULL], srcU32[p * 2ULL + 1ULL], flag);
      }
    } else {
      for (uint64_t p = workerId; p < fullPackets; p += numWorkers) {
        const uint8_t* s = srcBytes + p * 8ULL;
        const uint32_t v1 = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 8) |
                            (static_cast<uint32_t>(s[2]) << 16) | (static_cast<uint32_t>(s[3]) << 24);
        const uint32_t v2 = static_cast<uint32_t>(s[4]) | (static_cast<uint32_t>(s[5]) << 8) |
                            (static_cast<uint32_t>(s[6]) << 16) | (static_cast<uint32_t>(s[7]) << 24);
        storeLl16PacketRelaxed(&dstPkts[p], v1, v2, flag);
      }
    }
    const uint32_t tailBytes = static_cast<uint32_t>(originBytes & 7ULL);
    if (tailBytes != 0U && workerId == 0) {
      const uint8_t* s = srcBytes + fullPackets * 8ULL;
      uint32_t v1 = 0;
      uint32_t v2 = 0;
      for (uint32_t b = 0; b < tailBytes; ++b) {
        if (b < 4U) {
          v1 |= static_cast<uint32_t>(s[b]) << (b * 8U);
        } else {
          v2 |= static_cast<uint32_t>(s[b]) << ((b - 4U) * 8U);
        }
      }
      storeLl16PacketRelaxed(&dstPkts[fullPackets], v1, v2, flag);
    }
  } else {
    if (originBytes == 0) {
      if (workerId == 0) storeLl8PacketRelaxed(&dstPkts[0], 0U, flag);
      return;
    }
    const uint8_t* srcBytes = reinterpret_cast<const uint8_t*>(originPtr);
    const uint64_t fullPackets = originBytes >> 2;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(srcBytes) & 3ULL) == 0;
    if (aligned4) {
      const uint32_t* srcU32 = reinterpret_cast<const uint32_t*>(srcBytes);
      const uint64_t stride = numWorkers;
      const uint64_t stride4 = stride * 4ULL;
      const uint64_t unrollLimit = fullPackets > stride * 3ULL ? fullPackets - stride * 3ULL : 0ULL;
      uint64_t p = workerId;
      for (; allActiveBelow(p, unrollLimit); p += stride4) {
        const uint32_t v0 = srcU32[p];
        const uint32_t v1 = srcU32[p + stride];
        const uint32_t v2 = srcU32[p + stride * 2ULL];
        const uint32_t v3 = srcU32[p + stride * 3ULL];
        storeLl8PacketRelaxed(&dstPkts[p], v0, flag);
        storeLl8PacketRelaxed(&dstPkts[p + stride], v1, flag);
        storeLl8PacketRelaxed(&dstPkts[p + stride * 2ULL], v2, flag);
        storeLl8PacketRelaxed(&dstPkts[p + stride * 3ULL], v3, flag);
      }
      for (; p < fullPackets; p += stride) {
        storeLl8PacketRelaxed(&dstPkts[p], srcU32[p], flag);
      }
    } else {
      for (uint64_t p = workerId; p < fullPackets; p += numWorkers) {
        const uint8_t* s = srcBytes + p * 4ULL;
        const uint32_t v = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 8) |
                           (static_cast<uint32_t>(s[2]) << 16) | (static_cast<uint32_t>(s[3]) << 24);
        storeLl8PacketRelaxed(&dstPkts[p], v, flag);
      }
    }
    const uint32_t tailBytes = static_cast<uint32_t>(originBytes & 3ULL);
    if (tailBytes != 0U && workerId == 0) {
      const uint8_t* s = srcBytes + fullPackets * 4ULL;
      uint32_t v = 0;
      for (uint32_t b = 0; b < tailBytes; ++b) {
        v |= static_cast<uint32_t>(s[b]) << (b * 8U);
      }
      storeLl8PacketRelaxed(&dstPkts[fullPackets], v, flag);
    }
  }
}

template <typename PacketType>
MSCCLPP_DEVICE_INLINE void unpackPortPackets(const PacketType* srcPkts, void* dstPtr, uint64_t originBytes,
                                             uint32_t workerId, uint32_t numWorkers, uint32_t flag,
                                             int64_t maxSpinCount) {
  static_assert(std::is_same<PacketType, LL16Packet>::value || std::is_same<PacketType, LL8Packet>::value,
                "Unsupported packet type");
  if constexpr (std::is_same<PacketType, LL16Packet>::value) {
    if (originBytes == 0) {
      if (workerId == 0) {
        (void)srcPkts[0].read(flag, maxSpinCount);
        packetFenceAcquireSys();
      }
      return;
    }
    uint8_t* dstBytes = reinterpret_cast<uint8_t*>(dstPtr);
    const uint64_t fullPackets = originBytes >> 3;
    const bool aligned8 = (reinterpret_cast<uintptr_t>(dstBytes) & 7ULL) == 0;
    if (aligned8) {
      uint2* dstU2 = reinterpret_cast<uint2*>(dstBytes);
      const uint64_t stride = numWorkers;
      const uint64_t stride4 = stride * 4ULL;
      const uint64_t unrollLimit = fullPackets > stride * 3ULL ? fullPackets - stride * 3ULL : 0ULL;
      uint64_t p = workerId;
      for (; allActiveBelow(p, unrollLimit); p += stride4) {
        const uint64_t p0 = p;
        const uint64_t p1 = p + stride;
        const uint64_t p2 = p + stride * 2ULL;
        const uint64_t p3 = p + stride * 3ULL;
        uint2 v0, v1, v2, v3;
        const bool miss0 = srcPkts[p0].readOnce(flag, v0);
        const bool miss1 = srcPkts[p1].readOnce(flag, v1);
        const bool miss2 = srcPkts[p2].readOnce(flag, v2);
        const bool miss3 = srcPkts[p3].readOnce(flag, v3);
        if (miss0) v0 = srcPkts[p0].read(flag, maxSpinCount);
        if (miss1) v1 = srcPkts[p1].read(flag, maxSpinCount);
        if (miss2) v2 = srcPkts[p2].read(flag, maxSpinCount);
        if (miss3) v3 = srcPkts[p3].read(flag, maxSpinCount);
        dstU2[p0] = v0;
        dstU2[p1] = v1;
        dstU2[p2] = v2;
        dstU2[p3] = v3;
      }
      for (; p < fullPackets; p += stride) {
        dstU2[p] = srcPkts[p].read(flag, maxSpinCount);
      }
    } else if ((reinterpret_cast<uintptr_t>(dstBytes) & 3ULL) == 0) {
      uint32_t* dstU32 = reinterpret_cast<uint32_t*>(dstBytes);
      for (uint64_t p = workerId; p < fullPackets; p += numWorkers) {
        const uint2 val = srcPkts[p].read(flag, maxSpinCount);
        dstU32[p * 2ULL] = val.x;
        dstU32[p * 2ULL + 1ULL] = val.y;
      }
    } else {
      for (uint64_t p = workerId; p < fullPackets; p += numWorkers) {
        const uint2 val = srcPkts[p].read(flag, maxSpinCount);
        uint8_t* d = dstBytes + p * 8ULL;
        d[0] = static_cast<uint8_t>(val.x);
        d[1] = static_cast<uint8_t>(val.x >> 8);
        d[2] = static_cast<uint8_t>(val.x >> 16);
        d[3] = static_cast<uint8_t>(val.x >> 24);
        d[4] = static_cast<uint8_t>(val.y);
        d[5] = static_cast<uint8_t>(val.y >> 8);
        d[6] = static_cast<uint8_t>(val.y >> 16);
        d[7] = static_cast<uint8_t>(val.y >> 24);
      }
    }
    const uint32_t tailBytes = static_cast<uint32_t>(originBytes & 7ULL);
    if (tailBytes != 0U && workerId == 0) {
      const uint2 val = srcPkts[fullPackets].read(flag, maxSpinCount);
      uint8_t* d = dstBytes + fullPackets * 8ULL;
      for (uint32_t b = 0; b < tailBytes; ++b) {
        if (b < 4U) {
          d[b] = static_cast<uint8_t>(val.x >> (b * 8U));
        } else {
          d[b] = static_cast<uint8_t>(val.y >> ((b - 4U) * 8U));
        }
      }
    }
  } else {
    if (originBytes == 0) {
      if (workerId == 0) {
        (void)srcPkts[0].read(flag, maxSpinCount);
        packetFenceAcquireSys();
      }
      return;
    }
    uint8_t* dstBytes = reinterpret_cast<uint8_t*>(dstPtr);
    const uint64_t fullPackets = originBytes >> 2;
    const bool aligned4 = (reinterpret_cast<uintptr_t>(dstBytes) & 3ULL) == 0;
    if (aligned4) {
      uint32_t* dstU32 = reinterpret_cast<uint32_t*>(dstBytes);
      const uint64_t stride = numWorkers;
      const uint64_t stride4 = stride * 4ULL;
      const uint64_t unrollLimit = fullPackets > stride * 3ULL ? fullPackets - stride * 3ULL : 0ULL;
      uint64_t p = workerId;
      for (; allActiveBelow(p, unrollLimit); p += stride4) {
        const uint64_t p0 = p;
        const uint64_t p1 = p + stride;
        const uint64_t p2 = p + stride * 2ULL;
        const uint64_t p3 = p + stride * 3ULL;
        uint32_t v0, v1, v2, v3;
        const bool miss0 = srcPkts[p0].readOnce(flag, v0);
        const bool miss1 = srcPkts[p1].readOnce(flag, v1);
        const bool miss2 = srcPkts[p2].readOnce(flag, v2);
        const bool miss3 = srcPkts[p3].readOnce(flag, v3);
        if (miss0) v0 = srcPkts[p0].read(flag, maxSpinCount);
        if (miss1) v1 = srcPkts[p1].read(flag, maxSpinCount);
        if (miss2) v2 = srcPkts[p2].read(flag, maxSpinCount);
        if (miss3) v3 = srcPkts[p3].read(flag, maxSpinCount);
        dstU32[p0] = v0;
        dstU32[p1] = v1;
        dstU32[p2] = v2;
        dstU32[p3] = v3;
      }
      for (; p < fullPackets; p += stride) {
        dstU32[p] = srcPkts[p].read(flag, maxSpinCount);
      }
    } else {
      for (uint64_t p = workerId; p < fullPackets; p += numWorkers) {
        const uint32_t val = srcPkts[p].read(flag, maxSpinCount);
        uint8_t* d = dstBytes + p * 4ULL;
        d[0] = static_cast<uint8_t>(val);
        d[1] = static_cast<uint8_t>(val >> 8);
        d[2] = static_cast<uint8_t>(val >> 16);
        d[3] = static_cast<uint8_t>(val >> 24);
      }
    }
    const uint32_t tailBytes = static_cast<uint32_t>(originBytes & 3ULL);
    if (tailBytes != 0U && workerId == 0) {
      const uint32_t val = srcPkts[fullPackets].read(flag, maxSpinCount);
      uint8_t* d = dstBytes + fullPackets * 4ULL;
      for (uint32_t b = 0; b < tailBytes; ++b) {
        d[b] = static_cast<uint8_t>(val >> (b * 8U));
      }
    }
  }
}
#endif  // defined(MSCCLPP_DEVICE_COMPILE)
}  // namespace detail

/// Device-backend base handle without NIC atomics. Concurrent QP ownership is unsupported.
template <>
struct BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic> {
  /// Caller concurrency scope; only Exclusive is supported.
  using Concurrency = BasePortChannelDeviceHandle<PortChannelBackend::Host>::Concurrency;

  /// Default constructor producing an unassigned handle.
  MSCCLPP_HOST_DEVICE_INLINE BasePortChannelDeviceHandle() = default;

  /// Returns an opaque identifier for this channel's receive-visibility consistency domain,
  /// or `nullptr` if receive visibility is implicit and requires no explicit `DUMP`.
  /// Coalescing `completeReceiveVisibility()` across channels sharing a domain is supported
  /// within a single CTA (threads synchronized via `__syncwarp()` or `__syncthreads()`);
  /// consumers in other CTAs/SMs must perform their own system-scope acquire before reading payloads.
  /// @return Opaque consistency-domain pointer, or `nullptr` under `ReceiveVisibility::Implicit`.
  MSCCLPP_HOST_DEVICE_INLINE const void* consistencyDomain() const {
    return immediate_.implicitVisibility ? nullptr : immediate_.consistencyQp;
  }

  /// Number of packets required to carry `payloadBytes` (at least 1 packet for 0-byte synchronization).
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @param payloadBytes Number of payload bytes.
  /// @return Number of packets required.
  template <typename PacketType = LL16Packet>
  MSCCLPP_HOST_DEVICE_INLINE static constexpr uint64_t packetsForPayload(uint64_t payloadBytes) {
    static_assert(std::is_same<PacketType, LL16Packet>::value || std::is_same<PacketType, LL8Packet>::value,
                  "Unsupported packet type");
    constexpr uint64_t kPayloadBytes = sizeof(typename PacketType::Payload);
    return payloadBytes == 0 ? 1ULL : ((payloadBytes - 1ULL) / kPayloadBytes) + 1ULL;
  }

  /// Advance a non-zero 32-bit packet epoch flag, wrapping `0xffffffff` to `1` (never returning `0`).
  /// @param flag Current epoch flag.
  /// @return Next non-zero epoch flag.
  MSCCLPP_HOST_DEVICE_INLINE static constexpr uint32_t nextPacketFlag(uint32_t flag) {
    const uint32_t next = flag + 1U;
    return next == 0U ? 1U : next;
  }

#if defined(MSCCLPP_DEVICE_COMPILE)
  /// Put bytes between arbitrary registered memory handles without signaling.
  /// Transfers must fit in a single work request (up to 1 GiB).
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dst The destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param src The source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void put(const DeviceMemoryHandle& dst, uint64_t dstOffset, const DeviceMemoryHandle& src,
                                 uint64_t srcOffset, uint64_t size) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    immediate_.write<Mode>(dst, dstOffset, src, srcOffset, size, false);
  }
  /// Put bytes between arbitrary registered memory handles at a common offset without signaling.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dst The destination memory region.
  /// @param src The source memory region.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void put(const DeviceMemoryHandle& dst, const DeviceMemoryHandle& src, uint64_t offset,
                                 uint64_t size) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    put<Mode>(dst, offset, src, offset, size);
  }
  /// Put bytes between arbitrary registered memory handles and send an ordered peer notification.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dst The destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param src The source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithSignal(const DeviceMemoryHandle& dst, uint64_t dstOffset,
                                           const DeviceMemoryHandle& src, uint64_t srcOffset, uint64_t size) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    immediate_.write<Mode>(dst, dstOffset, src, srcOffset, size, true);
  }
  /// Put bytes at a common offset and send an ordered peer notification.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dst The destination memory region.
  /// @param src The source memory region.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithSignal(const DeviceMemoryHandle& dst, const DeviceMemoryHandle& src,
                                           uint64_t offset, uint64_t size) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    putWithSignal<Mode>(dst, offset, src, offset, size);
  }
  /// Put bytes, send an ordered peer notification, and wait for strict local send completion.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dst The destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param src The source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(const DeviceMemoryHandle& dst, uint64_t dstOffset,
                                                   const DeviceMemoryHandle& src, uint64_t srcOffset, uint64_t size,
                                                   int64_t maxSpinCount = 100000000) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    immediate_.writeAndFlush<Mode>(dst, dstOffset, src, srcOffset, size, true, maxSpinCount);
  }
  /// Put bytes at a common offset, signal, and wait for strict local send completion.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dst The destination memory region.
  /// @param src The source memory region.
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(const DeviceMemoryHandle& dst, const DeviceMemoryHandle& src,
                                                   uint64_t offset, uint64_t size, int64_t maxSpinCount = 100000000) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    putWithSignalAndFlush<Mode>(dst, offset, src, offset, size, maxSpinCount);
  }
  /// Cooperatively pack `originBytes` from `originPtr` into `srcPacketPtr + srcPacketOffset` using `PacketType`
  /// with non-zero epoch `flag`, synchronize workers via `sync()`, and post a plain RDMA WRITE from worker 0.
  /// Supports 0-byte synchronization packets and arbitrary unaligned pointers or tail byte counts without OOB access.
  /// Does not flush; do not reuse `srcPacketPtr` until `flush()` or peer acknowledgment. Packet-flag polling orders
  /// only payload carried inside the packets (or pure control barriers), not prior non-packet `put()` payloads under
  /// `ReceiveVisibility::Explicit`.
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @tparam Mode Caller concurrency scope; only `Concurrency::Exclusive` is supported.
  /// @tparam SyncFn Callable barrier invoked by all participating workers before worker 0 posts.
  /// @param dstPacketMem Remote registered destination packet memory handle.
  /// @param dstPacketOffset Byte offset into `dstPacketMem` (must be aligned to `alignof(PacketType)`).
  /// @param srcPacketMem Local registered source packet memory handle.
  /// @param srcPacketPtr Local GPU pointer corresponding to `srcPacketMem` (must match `srcPacketMem.addr`).
  /// @param srcPacketOffset Byte offset into `srcPacketMem` / `srcPacketPtr` (must be aligned to
  /// `alignof(PacketType)`).
  /// @param originPtr Source payload pointer (may be `nullptr` when `originBytes == 0`).
  /// @param originBytes Number of payload bytes to pack and send.
  /// @param workerId Zero-based index of this worker among participating workers (`workerId == 0` posts).
  /// @param numWorkers Total number of participating workers.
  /// @param flag Non-zero 32-bit epoch flag written into every packet.
  /// @param sync Barrier synchronizing all workers' writes to `srcPacketPtr` before worker 0 posts.
  template <typename PacketType = LL16Packet, Concurrency Mode = Concurrency::Exclusive, typename SyncFn>
  MSCCLPP_DEVICE_INLINE void putPackets(const DeviceMemoryHandle& dstPacketMem, uint64_t dstPacketOffset,
                                        const DeviceMemoryHandle& srcPacketMem, void* srcPacketPtr,
                                        uint64_t srcPacketOffset, const void* originPtr, uint64_t originBytes,
                                        uint32_t workerId, uint32_t numWorkers, uint32_t flag, SyncFn&& sync) {
    static_assert(std::is_same<PacketType, LL16Packet>::value || std::is_same<PacketType, LL8Packet>::value,
                  "Unsupported packet type");
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    detail::immediateRequire(flag != 0U, "Packet flag must be non-zero");
    detail::immediateRequire(numWorkers > 0U && workerId < numWorkers, "Invalid packet worker index");
    detail::immediateRequire(srcPacketPtr != nullptr && (originBytes == 0 || originPtr != nullptr),
                             "Packet source buffer is null");
    detail::immediateRequire(reinterpret_cast<uintptr_t>(srcPacketPtr) == srcPacketMem.addr,
                             "Source packet pointer must match source memory handle");
    detail::immediateRequire(((reinterpret_cast<uintptr_t>(srcPacketPtr) + srcPacketOffset) % alignof(PacketType)) == 0,
                             "Source packet offset must be aligned to packet alignment");
    detail::immediateRequire(((dstPacketMem.addr + dstPacketOffset) % alignof(PacketType)) == 0,
                             "Destination packet offset must be aligned to packet alignment");
    const uint64_t wireBytes = detail::packetWireBytes<PacketType>(originBytes);
    auto* dstPkts = reinterpret_cast<PacketType*>(reinterpret_cast<uint8_t*>(srcPacketPtr) + srcPacketOffset);
    detail::packPortPackets<PacketType>(dstPkts, originPtr, originBytes, workerId, numWorkers, flag);
    sync();
    if (workerId == 0U) {
      put<Mode>(dstPacketMem, dstPacketOffset, srcPacketMem, srcPacketOffset, wireBytes);
    }
  }
  /// Single-thread overload of `putPackets()` (`workerId = 0`, `numWorkers = 1`, no barrier).
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @tparam Mode Caller concurrency scope; only `Concurrency::Exclusive` is supported.
  /// @param dstPacketMem Remote registered destination packet memory handle.
  /// @param dstPacketOffset Byte offset into `dstPacketMem` (must be aligned to `alignof(PacketType)`).
  /// @param srcPacketMem Local registered source packet memory handle.
  /// @param srcPacketPtr Local GPU pointer corresponding to `srcPacketMem`.
  /// @param srcPacketOffset Byte offset into `srcPacketMem` / `srcPacketPtr` (must be aligned to
  /// `alignof(PacketType)`).
  /// @param originPtr Source payload pointer (may be `nullptr` when `originBytes == 0`).
  /// @param originBytes Number of payload bytes to pack and send.
  /// @param flag Non-zero 32-bit epoch flag written into every packet.
  template <typename PacketType = LL16Packet, Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putPackets(const DeviceMemoryHandle& dstPacketMem, uint64_t dstPacketOffset,
                                        const DeviceMemoryHandle& srcPacketMem, void* srcPacketPtr,
                                        uint64_t srcPacketOffset, const void* originPtr, uint64_t originBytes,
                                        uint32_t flag) {
    putPackets<PacketType, Mode>(dstPacketMem, dstPacketOffset, srcPacketMem, srcPacketPtr, srcPacketOffset, originPtr,
                                 originBytes, /*workerId=*/0U, /*numWorkers=*/1U, flag, []() {});
  }
  /// Send a single packet directly from registers via an inline RDMA WRITE without requiring a local source buffer.
  /// Useful for 16-byte BlueFlame credit/control packets.
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @tparam Mode Caller concurrency scope; only `Concurrency::Exclusive` is supported.
  /// @param dstPacketMem Remote registered destination packet memory handle.
  /// @param dstPacketOffset Byte offset into `dstPacketMem` (must be aligned to `alignof(PacketType)`).
  /// @param payload Packet payload (`uint2` for `LL16Packet`, `uint32_t` for `LL8Packet`).
  /// @param flag Non-zero 32-bit epoch flag.
  template <typename PacketType = LL16Packet, Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putInlinePacket(const DeviceMemoryHandle& dstPacketMem, uint64_t dstPacketOffset,
                                             typename PacketType::Payload payload, uint32_t flag) {
    static_assert(std::is_same<PacketType, LL16Packet>::value || std::is_same<PacketType, LL8Packet>::value,
                  "Unsupported packet type");
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    detail::immediateRequire(flag != 0U, "Packet flag must be non-zero");
    detail::immediateRequire(((dstPacketMem.addr + dstPacketOffset) % alignof(PacketType)) == 0,
                             "Destination packet offset must be aligned to packet alignment");
    if constexpr (std::is_same<PacketType, LL16Packet>::value) {
      const uint32_t words[4] = {payload.x, flag, payload.y, flag};
      immediate_.writeInlineWords<Mode>(dstPacketMem, dstPacketOffset, words);
    } else {
      const uint32_t words[2] = {payload, flag};
      immediate_.writeInlineWords<Mode>(dstPacketMem, dstPacketOffset, words);
    }
  }
  /// Poll and unpack a single packet at `packetIndex` in `recvPacketPtr`.
  /// Useful for peeking at an in-band header packet before unpacking the remaining payload.
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @param recvPacketPtr Base pointer to the local receive packet buffer (aligned to `alignof(PacketType)`).
  /// @param packetIndex Packet index (byte offset is `packetIndex * sizeof(PacketType)`).
  /// @param flag Non-zero 32-bit epoch flag to match.
  /// @param maxSpinCount Maximum spin iterations before asserting; negative spins indefinitely.
  /// @return Unpacked payload (`uint2` for `LL16Packet`, `uint32_t` for `LL8Packet`).
  template <typename PacketType = LL16Packet>
  MSCCLPP_DEVICE_INLINE static typename PacketType::Payload unpackPacket(const void* recvPacketPtr,
                                                                         uint64_t packetIndex, uint32_t flag,
                                                                         int64_t maxSpinCount = -1) {
    static_assert(std::is_same<PacketType, LL16Packet>::value || std::is_same<PacketType, LL8Packet>::value,
                  "Unsupported packet type");
    detail::immediateRequire(flag != 0U, "Packet flag must be non-zero");
    detail::immediateRequire(
        recvPacketPtr != nullptr && (reinterpret_cast<uintptr_t>(recvPacketPtr) % alignof(PacketType)) == 0,
        "Receive packet buffer must be non-null and aligned");
    const auto payload = reinterpret_cast<const PacketType*>(recvPacketPtr)[packetIndex].read(flag, maxSpinCount);
    detail::packetFenceAcquireSys();
    return payload;
  }
  /// Cooperatively poll and unpack `originBytes` from `recvPacketPtr + recvPacketOffset` into `dstPtr`.
  /// Supports 0-byte synchronization packets and arbitrary unaligned pointers or tail byte counts without OOB access.
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @param recvPacketPtr Base pointer to the local receive packet buffer.
  /// @param recvPacketOffset Byte offset into `recvPacketPtr` (must be aligned to `alignof(PacketType)`).
  /// @param dstPtr Destination payload pointer (may be `nullptr` when `originBytes == 0`).
  /// @param originBytes Number of payload bytes to unpack.
  /// @param workerId Zero-based index of this worker among participating workers.
  /// @param numWorkers Total number of participating workers.
  /// @param flag Non-zero 32-bit epoch flag to match.
  /// @param maxSpinCount Maximum spin iterations before asserting; negative spins indefinitely.
  template <typename PacketType = LL16Packet>
  MSCCLPP_DEVICE_INLINE static void unpackPackets(const void* recvPacketPtr, uint64_t recvPacketOffset, void* dstPtr,
                                                  uint64_t originBytes, uint32_t workerId, uint32_t numWorkers,
                                                  uint32_t flag, int64_t maxSpinCount = -1) {
    static_assert(std::is_same<PacketType, LL16Packet>::value || std::is_same<PacketType, LL8Packet>::value,
                  "Unsupported packet type");
    detail::immediateRequire(flag != 0U, "Packet flag must be non-zero");
    detail::immediateRequire(numWorkers > 0U && workerId < numWorkers, "Invalid packet worker index");
    detail::immediateRequire(recvPacketPtr != nullptr && (originBytes == 0 || dstPtr != nullptr),
                             "Packet receive buffer is null");
    detail::immediateRequire(
        ((reinterpret_cast<uintptr_t>(recvPacketPtr) + recvPacketOffset) % alignof(PacketType)) == 0,
        "Receive packet offset must be aligned to packet alignment");
    const auto* srcPkts =
        reinterpret_cast<const PacketType*>(reinterpret_cast<const uint8_t*>(recvPacketPtr) + recvPacketOffset);
    detail::unpackPortPackets<PacketType>(srcPkts, dstPtr, originBytes, workerId, numWorkers, flag, maxSpinCount);
  }
  /// Single-thread overload of `unpackPackets()` (`workerId = 0`, `numWorkers = 1`).
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @param recvPacketPtr Base pointer to the local receive packet buffer.
  /// @param recvPacketOffset Byte offset into `recvPacketPtr` (must be aligned to `alignof(PacketType)`).
  /// @param dstPtr Destination payload pointer (may be `nullptr` when `originBytes == 0`).
  /// @param originBytes Number of payload bytes to unpack.
  /// @param flag Non-zero 32-bit epoch flag to match.
  /// @param maxSpinCount Maximum spin iterations before asserting; negative spins indefinitely.
  template <typename PacketType = LL16Packet>
  MSCCLPP_DEVICE_INLINE static void unpackPackets(const void* recvPacketPtr, uint64_t recvPacketOffset, void* dstPtr,
                                                  uint64_t originBytes, uint32_t flag, int64_t maxSpinCount = -1) {
    unpackPackets<PacketType>(recvPacketPtr, recvPacketOffset, dstPtr, originBytes, /*workerId=*/0U, /*numWorkers=*/1U,
                              flag, maxSpinCount);
  }
  /// Send a signal without a payload.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void signal() {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    immediate_.write<Mode>(immediate_.remoteControl, 0, immediate_.scratch, 0, 0, true);
  }
  /// Send a signal without a payload, carrying 2 bits of metadata in the WRITE_WITH_IMM immediate.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void signalWithMeta(uint32_t meta) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    immediate_.write<Mode>(immediate_.remoteControl, 0, immediate_.scratch, 0, 0, true, 0, meta);
  }
  /// Wait for strict local completion of all posted sends.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void flush(int64_t maxSpinCount = 100000000) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    immediate_.flush<Mode>(maxSpinCount);
  }
  /// Progress one receive completion without consuming a semaphore notification.
  /// Accumulation requires the receiving QP owner to call progress(), poll() or wait().
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  /// @return true if a receive completion was processed.
  MSCCLPP_DEVICE_INLINE bool progress(int64_t maxSpinCount = 100000000) { return immediate_.progress(maxSpinCount); }
  /// Progress incoming control and send deferred ACKs without blocking on peer application.
  /// Returns true when every posted accumulation has a peer application ACK.
  /// This does not drain local sends or establish application payload consumption.
  MSCCLPP_DEVICE_INLINE bool pollAccumulates() { return immediate_.pollAccumulates(); }
  /// Add a signed delta modulo 2^64 to an aligned remote word using receiver-local GPU atomics.
  /// General and compact commands share a bounded credit window with cumulative peer acknowledgments.
  /// Local flush() alone does not establish peer application. Keep both QP owners progressing.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dst The destination memory region.
  /// @param dstOffset The 8-byte-aligned offset into the destination memory region.
  /// @param value The signed 64-bit delta to add.
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void accumulate(const DeviceMemoryHandle& dst, uint64_t dstOffset, int64_t value,
                                        int64_t maxSpinCount = 100000000) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    detail::immediateRequire((dst.addr + dstOffset) % sizeof(uint64_t) == 0,
                             "Immediate accumulation destination alignment error");
    immediate_.reserveAccumulate(maxSpinCount);
    immediate_.submitCommand<Mode>(dst, dstOffset, value, maxSpinCount);
  }
  /// Put bytes between registered memory handles followed by a receiver-applied addition.
  /// The receiver establishes payload visibility before release-publishing the addition.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dst The destination memory region.
  /// @param dstOffset The offset into the destination memory region.
  /// @param src The source memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  /// @param acc The memory region of the accumulated word.
  /// @param accOffset The 8-byte-aligned offset of the accumulated word in `acc`.
  /// @param value The signed 64-bit delta to add.
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithAccumulate(const DeviceMemoryHandle& dst, uint64_t dstOffset,
                                               const DeviceMemoryHandle& src, uint64_t srcOffset, uint64_t size,
                                               const DeviceMemoryHandle& acc, uint64_t accOffset, int64_t value,
                                               int64_t maxSpinCount = 100000000) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    detail::immediateRequire((acc.addr + accOffset) % sizeof(uint64_t) == 0,
                             "Immediate accumulation destination alignment error");
    immediate_.reserveAccumulate(maxSpinCount);
    if (immediate_.useCompact(acc, accOffset, value)) {
      immediate_.submitCompact<Mode>(dst, dstOffset, src, srcOffset, size, maxSpinCount);
    } else {
      put<Mode>(dst, dstOffset, src, srcOffset, size);
      immediate_.submitCommand<Mode>(acc, accOffset, value, maxSpinCount);
    }
  }
  /// Wait for peer application of posted accumulations, then drain local sends.
  /// Unlike flush(), this requires continued progress by the peer's QP owner.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void flushAccumulates(int64_t maxSpinCount = 100000000) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    immediate_.flushAccumulates<Mode>(maxSpinCount);
  }
  /// Consume one validated peer notification, if available.
  /// @return true if a peer notification was consumed.
  MSCCLPP_DEVICE_INLINE bool poll() { return immediate_.poll(); }
  /// Wait for a validated peer notification and payload visibility.
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  MSCCLPP_DEVICE_INLINE void wait(int64_t maxSpinCount = 100000000) { immediate_.wait(maxSpinCount); }
  /// Wait for a validated peer notification without flushing payload visibility.
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  /// @return true if the caller must invoke completeReceiveVisibility() or postReceiveVisibility() /
  /// waitReceiveVisibility() before reading received payloads.
  MSCCLPP_DEVICE_INLINE bool waitWithoutFlush(int64_t maxSpinCount = 100000000) {
    return immediate_.waitWithoutFlush(maxSpinCount);
  }
  /// Wait for a validated peer notification without flushing payload visibility, returning 2-bit signal metadata.
  /// @param metaOut Optional output pointer receiving the 2-bit metadata (0..3) carried in the immediate.
  /// @return true if the caller must invoke completeReceiveVisibility() or postReceiveVisibility() /
  /// waitReceiveVisibility() before reading received payloads.
  MSCCLPP_DEVICE_INLINE bool waitWithoutFlushWithMeta(uint32_t* metaOut, int64_t maxSpinCount = 100000000) {
    return immediate_.waitWithoutFlushWithMeta(metaOut, maxSpinCount);
  }
  /// Flush receive DMA visibility for payloads whose notifications were consumed with waitWithoutFlush().
  /// Coalesced calls across channels sharing a consistencyDomain() are valid within a single CTA.
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  MSCCLPP_DEVICE_INLINE void completeReceiveVisibility(int64_t maxSpinCount = 100000000) {
    immediate_.completeReceiveVisibility(maxSpinCount);
  }
  /// Opaque ticket returned by postReceiveVisibility() and consumed by waitReceiveVisibility().
  using ReceiveVisibilityTicket = detail::GpuNetIoImmediateDeviceHandle::ReceiveDmaTicket;
  /// Post an asynchronous receive DMA visibility flush and return a ticket for waitReceiveVisibility().
  MSCCLPP_DEVICE_INLINE ReceiveVisibilityTicket postReceiveVisibility(int64_t maxSpinCount = 100000000) {
    return immediate_.postReceiveVisibility(maxSpinCount);
  }
  /// Wait for a previously posted receive DMA visibility flush ticket to complete.
  MSCCLPP_DEVICE_INLINE void waitReceiveVisibility(const ReceiveVisibilityTicket& ticket,
                                                   int64_t maxSpinCount = 100000000) {
    immediate_.waitReceiveVisibility(ticket, maxSpinCount);
  }
#endif

 private:
  detail::GpuNetIoImmediateDeviceHandle immediate_{};

  friend struct BasePortChannel;
  friend struct PortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>;
  template <typename Handle>
  friend MSCCLPP_HOST_DEVICE_INLINE detail::GpuNetIoImmediateDeviceHandle& detail::immediateHandle(Handle& handle);
  template <typename Handle>
  friend MSCCLPP_HOST_DEVICE_INLINE const detail::GpuNetIoImmediateDeviceHandle& detail::immediateHandle(
      const Handle& handle);

  MSCCLPP_HOST_DEVICE_INLINE explicit BasePortChannelDeviceHandle(detail::GpuNetIoImmediateDeviceHandle immediate)
      : immediate_(immediate) {}
};

namespace detail {
template <typename Handle>
MSCCLPP_HOST_DEVICE_INLINE GpuNetIoImmediateDeviceHandle& immediateHandle(Handle& handle) {
  return handle.immediate_;
}
template <typename Handle>
MSCCLPP_HOST_DEVICE_INLINE const GpuNetIoImmediateDeviceHandle& immediateHandle(const Handle& handle) {
  return handle.immediate_;
}
}  // namespace detail

/// Atomic-free channel handle with registered-memory bindings.
template <>
struct PortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>
    : BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic> {
  DeviceMemoryHandle dstMemory_{};  ///< Bound remote region.
  DeviceMemoryHandle srcMemory_{};  ///< Bound local region.
  uint64_t dstBytes_ = 0;           ///< Destination capacity in bytes.
  uint64_t srcBytes_ = 0;           ///< Source capacity in bytes.

  /// Default constructor producing an unassigned handle.
  MSCCLPP_HOST_DEVICE_INLINE PortChannelDeviceHandle() = default;
  /// Construct a bound handle from a base handle and registered-memory metadata.
  /// @param base The base atomic-free channel handle.
  /// @param dstMemory The bound remote destination memory handle.
  /// @param srcMemory The bound local source memory handle.
  /// @param dstBytes The destination capacity in bytes.
  /// @param srcBytes The source capacity in bytes.
  MSCCLPP_HOST_DEVICE_INLINE PortChannelDeviceHandle(
      BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic> base, DeviceMemoryHandle dstMemory,
      DeviceMemoryHandle srcMemory, uint64_t dstBytes, uint64_t srcBytes)
      : BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>(base),
        dstMemory_(dstMemory),
        srcMemory_(srcMemory),
        dstBytes_(dstBytes),
        srcBytes_(srcBytes) {}

#if defined(MSCCLPP_DEVICE_COMPILE)
  using BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::put;
  using BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::putWithSignal;
  using BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::putWithSignalAndFlush;
  using BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::accumulate;
  using BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::putWithAccumulate;
  using BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::putPackets;
  using BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::putInlinePacket;
  /// Put bytes without signaling. Offsets and byte counts need not be word aligned; transfers must be <= 1 GiB.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void put(uint64_t dstOffset, uint64_t srcOffset, uint64_t size) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    validate(dstOffset, srcOffset, size);
    immediate_.write<Mode>(dstMemory_, dstOffset, srcMemory_, srcOffset, size, false);
  }
  /// Put bytes at the same offset in each region.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void put(uint64_t offset, uint64_t size) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    put<Mode>(offset, offset, size);
  }
  /// Cooperatively pack and send packets using the channel's bound `dstMemory_` and `srcMemory_` handles.
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @tparam Mode Caller concurrency scope; only `Concurrency::Exclusive` is supported.
  /// @tparam SyncFn Callable barrier invoked by all participating workers before worker 0 posts.
  /// @param dstPacketOffset Byte offset into bound `dstMemory_` (aligned to `alignof(PacketType)`).
  /// @param srcPacketOffset Byte offset into bound `srcMemory_` (aligned to `alignof(PacketType)`).
  /// @param originPtr Source payload pointer (may be `nullptr` when `originBytes == 0`).
  /// @param originBytes Number of payload bytes to pack and send.
  /// @param workerId Zero-based index of this worker among participating workers (`workerId == 0` posts).
  /// @param numWorkers Total number of participating workers.
  /// @param flag Non-zero 32-bit epoch flag written into every packet.
  /// @param sync Barrier synchronizing all workers' writes before worker 0 posts.
  template <typename PacketType = LL16Packet, Concurrency Mode = Concurrency::Exclusive, typename SyncFn>
  MSCCLPP_DEVICE_INLINE void putPackets(uint64_t dstPacketOffset, uint64_t srcPacketOffset, const void* originPtr,
                                        uint64_t originBytes, uint32_t workerId, uint32_t numWorkers, uint32_t flag,
                                        SyncFn&& sync) {
    putPackets<PacketType, Mode>(dstPacketOffset, reinterpret_cast<void*>(srcMemory_.addr), srcPacketOffset, originPtr,
                                 originBytes, workerId, numWorkers, flag, std::forward<SyncFn>(sync));
  }
  /// Cooperatively pack and send packets using bound `dstMemory_` / `srcMemory_` with an explicit `srcPacketPtr`.
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @tparam Mode Caller concurrency scope; only `Concurrency::Exclusive` is supported.
  /// @tparam SyncFn Callable barrier invoked by all participating workers before worker 0 posts.
  /// @param dstPacketOffset Byte offset into bound `dstMemory_` (aligned to `alignof(PacketType)`).
  /// @param srcPacketPtr Local GPU pointer corresponding to bound `srcMemory_`.
  /// @param srcPacketOffset Byte offset into bound `srcMemory_` / `srcPacketPtr` (aligned to `alignof(PacketType)`).
  /// @param originPtr Source payload pointer (may be `nullptr` when `originBytes == 0`).
  /// @param originBytes Number of payload bytes to pack and send.
  /// @param workerId Zero-based index of this worker among participating workers (`workerId == 0` posts).
  /// @param numWorkers Total number of participating workers.
  /// @param flag Non-zero 32-bit epoch flag written into every packet.
  /// @param sync Barrier synchronizing all workers' writes before worker 0 posts.
  template <typename PacketType = LL16Packet, Concurrency Mode = Concurrency::Exclusive, typename SyncFn>
  MSCCLPP_DEVICE_INLINE void putPackets(uint64_t dstPacketOffset, void* srcPacketPtr, uint64_t srcPacketOffset,
                                        const void* originPtr, uint64_t originBytes, uint32_t workerId,
                                        uint32_t numWorkers, uint32_t flag, SyncFn&& sync) {
    const uint64_t wireBytes = detail::packetWireBytes<PacketType>(originBytes);
    validate(dstPacketOffset, srcPacketOffset, wireBytes);
    BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::putPackets<PacketType, Mode>(
        dstMemory_, dstPacketOffset, srcMemory_, srcPacketPtr, srcPacketOffset, originPtr, originBytes, workerId,
        numWorkers, flag, std::forward<SyncFn>(sync));
  }
  /// Single-thread overload of `putPackets()` using bound `dstMemory_` and `srcMemory_`.
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @tparam Mode Caller concurrency scope; only `Concurrency::Exclusive` is supported.
  /// @param dstPacketOffset Byte offset into bound `dstMemory_` (aligned to `alignof(PacketType)`).
  /// @param srcPacketOffset Byte offset into bound `srcMemory_` (aligned to `alignof(PacketType)`).
  /// @param originPtr Source payload pointer (may be `nullptr` when `originBytes == 0`).
  /// @param originBytes Number of payload bytes to pack and send.
  /// @param flag Non-zero 32-bit epoch flag written into every packet.
  template <typename PacketType = LL16Packet, Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putPackets(uint64_t dstPacketOffset, uint64_t srcPacketOffset, const void* originPtr,
                                        uint64_t originBytes, uint32_t flag) {
    putPackets<PacketType, Mode>(dstPacketOffset, reinterpret_cast<void*>(srcMemory_.addr), srcPacketOffset, originPtr,
                                 originBytes, flag);
  }
  /// Single-thread overload of `putPackets()` using bound `dstMemory_` / `srcMemory_` with an explicit `srcPacketPtr`.
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @tparam Mode Caller concurrency scope; only `Concurrency::Exclusive` is supported.
  /// @param dstPacketOffset Byte offset into bound `dstMemory_` (aligned to `alignof(PacketType)`).
  /// @param srcPacketPtr Local GPU pointer corresponding to bound `srcMemory_`.
  /// @param srcPacketOffset Byte offset into bound `srcMemory_` / `srcPacketPtr` (aligned to `alignof(PacketType)`).
  /// @param originPtr Source payload pointer (may be `nullptr` when `originBytes == 0`).
  /// @param originBytes Number of payload bytes to pack and send.
  /// @param flag Non-zero 32-bit epoch flag written into every packet.
  template <typename PacketType = LL16Packet, Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putPackets(uint64_t dstPacketOffset, void* srcPacketPtr, uint64_t srcPacketOffset,
                                        const void* originPtr, uint64_t originBytes, uint32_t flag) {
    const uint64_t wireBytes = detail::packetWireBytes<PacketType>(originBytes);
    validate(dstPacketOffset, srcPacketOffset, wireBytes);
    BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::putPackets<PacketType, Mode>(
        dstMemory_, dstPacketOffset, srcMemory_, srcPacketPtr, srcPacketOffset, originPtr, originBytes, flag);
  }
  /// Send a single packet directly from registers into bound `dstMemory_` via an inline RDMA WRITE.
  /// @tparam PacketType The packet type (`LL16Packet` or `LL8Packet`).
  /// @tparam Mode Caller concurrency scope; only `Concurrency::Exclusive` is supported.
  /// @param dstPacketOffset Byte offset into bound `dstMemory_` (aligned to `alignof(PacketType)`).
  /// @param payload Packet payload (`uint2` for `LL16Packet`, `uint32_t` for `LL8Packet`).
  /// @param flag Non-zero 32-bit epoch flag.
  template <typename PacketType = LL16Packet, Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putInlinePacket(uint64_t dstPacketOffset, typename PacketType::Payload payload,
                                             uint32_t flag) {
    detail::immediateRequire(dstPacketOffset <= dstBytes_ && sizeof(PacketType) <= dstBytes_ - dstPacketOffset,
                             "Immediate WRITE out of bounds");
    BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::putInlinePacket<PacketType, Mode>(
        dstMemory_, dstPacketOffset, payload, flag);
  }
  /// Put bytes and send an ordered peer notification.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithSignal(uint64_t dstOffset, uint64_t srcOffset, uint64_t size) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    validate(dstOffset, srcOffset, size);
    immediate_.write<Mode>(dstMemory_, dstOffset, srcMemory_, srcOffset, size, true);
  }
  /// Put bytes and send an ordered peer notification carrying 2 bits of metadata in the WRITE_WITH_IMM immediate.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithSignalMeta(uint64_t dstOffset, uint64_t srcOffset, uint64_t size, uint32_t meta) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    validate(dstOffset, srcOffset, size);
    immediate_.write<Mode>(dstMemory_, dstOffset, srcMemory_, srcOffset, size, true, 0, meta);
  }
  /// Put bytes and send an ordered peer notification without waiting for BlueFlame SMEM source release.
  /// Caller must invoke waitBlueFlameSource() before reusing the BlueFlame slot or exiting the CTA.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE bool putWithSignalDeferredBf(uint64_t dstOffset, uint64_t srcOffset, uint64_t size) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    validate(dstOffset, srcOffset, size);
    return immediate_.write<Mode, /*WaitBlueFlameSource=*/false>(dstMemory_, dstOffset, srcMemory_, srcOffset, size,
                                                                 true);
  }
  /// Put bytes and send an ordered peer notification carrying 2 bits of metadata without waiting for BlueFlame SMEM
  /// source release. Caller must invoke waitBlueFlameSource() before reusing the BlueFlame slot or exiting the CTA.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE bool putWithSignalMetaDeferredBf(uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                                         uint32_t meta) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    validate(dstOffset, srcOffset, size);
    return immediate_.write<Mode, /*WaitBlueFlameSource=*/false>(dstMemory_, dstOffset, srcMemory_, srcOffset, size,
                                                                 true, 0, meta);
  }
  /// Complete any deferred BlueFlame TMA source wait on this thread.
  MSCCLPP_DEVICE_INLINE static void waitBlueFlameSource(bool pending) {
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    if (pending) bulkStoreWaitSource();
#else
    (void)pending;
#endif
  }
  /// Put and signal using the same offset in each region.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithSignal(uint64_t offset, uint64_t size) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    putWithSignal<Mode>(offset, offset, size);
  }
  /// Put, signal and wait for strict local send completion.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                                   int64_t maxSpinCount = 100000000) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    validate(dstOffset, srcOffset, size);
    immediate_.writeAndFlush<Mode>(dstMemory_, dstOffset, srcMemory_, srcOffset, size, true, maxSpinCount);
  }
  /// Put, signal and flush using the same offset in each region.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param offset The common offset into the destination and source memory regions.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithSignalAndFlush(uint64_t offset, uint64_t size) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    putWithSignalAndFlush<Mode>(offset, offset, size);
  }
  /// Add a signed delta modulo 2^64 to an aligned remote word using receiver-local GPU atomics.
  /// General and compact commands share a bounded credit window with cumulative peer acknowledgments.
  /// Local flush() alone does not establish peer application. Keep both QP owners progressing.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dstOffset The 8-byte-aligned offset into the destination memory region.
  /// @param value The signed 64-bit delta to add.
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void accumulate(uint64_t dstOffset, int64_t value, int64_t maxSpinCount = 100000000) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    validateAccumulate(dstOffset);
    immediate_.reserveAccumulate(maxSpinCount);
    immediate_.submitCommand<Mode>(dstMemory_, dstOffset, value, maxSpinCount);
  }
  /// Put bytes followed by a receiver-applied addition to the bound destination region.
  /// The receiver establishes payload visibility before release-publishing the addition.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  /// @param dstOffset The offset into the destination memory region.
  /// @param srcOffset The offset into the source memory region.
  /// @param size The size of the transfer in bytes (up to 1 GiB).
  /// @param accOffset The 8-byte-aligned destination offset for the accumulation.
  /// @param value The signed 64-bit delta to add.
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void putWithAccumulate(uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                               uint64_t accOffset, int64_t value, int64_t maxSpinCount = 100000000) {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    validate(dstOffset, srcOffset, size);
    validateAccumulate(accOffset);
    immediate_.reserveAccumulate(maxSpinCount);
    if (immediate_.useCompact(dstMemory_, accOffset, value)) {
      immediate_.submitCompact<Mode>(dstMemory_, dstOffset, srcMemory_, srcOffset, size, maxSpinCount);
    } else {
      put<Mode>(dstOffset, srcOffset, size);
      immediate_.submitCommand<Mode>(dstMemory_, accOffset, value, maxSpinCount);
    }
  }

 private:
  MSCCLPP_DEVICE_INLINE void validateAccumulate(uint64_t offset) {
    detail::immediateRequire(offset <= dstBytes_ && sizeof(uint64_t) <= dstBytes_ - offset &&
                                 (dstMemory_.addr + offset) % sizeof(uint64_t) == 0,
                             "Immediate accumulation destination bounds/alignment error");
  }

  MSCCLPP_DEVICE_INLINE void validate(uint64_t dstOffset, uint64_t srcOffset, uint64_t size) {
    detail::immediateRequire(dstOffset <= dstBytes_ && size <= dstBytes_ - dstOffset && srcOffset <= srcBytes_ &&
                                 size <= srcBytes_ - srcOffset,
                             "Immediate WRITE out of bounds");
  }
#endif
};

}  // namespace mscclpp

#endif  // MSCCLPP_PORT_CHANNEL_DEVICE_HPP_
