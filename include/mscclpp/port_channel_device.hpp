// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_PORT_CHANNEL_DEVICE_HPP_
#define MSCCLPP_PORT_CHANNEL_DEVICE_HPP_

#include "fifo_device.hpp"
#include "gpunetio_device.hpp"
#include "gpunetio_immediate_device.hpp"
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
  /// Send a signal without a payload.
  /// @tparam Mode Caller concurrency scope (must be Concurrency::Exclusive).
  template <Concurrency Mode = Concurrency::Exclusive>
  MSCCLPP_DEVICE_INLINE void signal() {
    static_assert(Mode == Concurrency::Exclusive, "DeviceNoAtomic requires Concurrency::Exclusive");
    immediate_.write<Mode>(immediate_.remoteControl, 0, immediate_.scratch, 0, 0, true);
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
  /// @return true if the caller must invoke completeReceiveVisibility() before reading received payloads.
  MSCCLPP_DEVICE_INLINE bool waitWithoutFlush(int64_t maxSpinCount = 100000000) {
    return immediate_.waitWithoutFlush(maxSpinCount);
  }
  /// Flush receive DMA visibility for payloads whose notifications were consumed with waitWithoutFlush().
  /// Coalesced calls across channels sharing a consistencyDomain() are valid within a single CTA.
  /// @param maxSpinCount Maximum spin iterations before trapping; negative disables timeout.
  MSCCLPP_DEVICE_INLINE void completeReceiveVisibility(int64_t maxSpinCount = 100000000) {
    immediate_.completeReceiveVisibility(maxSpinCount);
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
