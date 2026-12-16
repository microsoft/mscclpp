// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_HYBRID_PORT_CHANNEL_HPP_
#define MSCCLPP_HYBRID_PORT_CHANNEL_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "env.hpp"
#include "errors.hpp"
#include "gpu_utils.hpp"
#include "hybrid_port_channel_device.hpp"
#include "port_channel.hpp"

namespace mscclpp {

/// Default aggregate LL16 payload threshold in bytes for 1-QP hybrid transfers (32 KB).
inline constexpr uint64_t kDefaultSingleQpLl16Threshold = 32ULL * 1024ULL;

/// Default aggregate/group LL16 payload threshold in bytes for multi-QP hybrid transfers (16 KB aggregate).
inline constexpr uint64_t kDefaultMultiQpLl16Threshold = 16ULL * 1024ULL;

/// Default number of slots in each LL16 scratch ring half.
inline constexpr uint32_t kDefaultLl16RingSlots = 4U;

/// Resolve the default aggregate/group LL16 message-size threshold in bytes for hybrid Data Direct visibility
/// transfers. If `MSCCLPP_GPUNETIO_LL16_THRESHOLD` is set to a non-negative value, returns that aggregate threshold.
/// Otherwise returns 32 KB for 1-QP (`numQps <= 1`) and 16 KB aggregate for multi-QP (`numQps > 1`).
/// @param numQps Number of QPs participating in the transfer group (default: 1).
/// @return Aggregate/group message threshold in bytes (0 disables the LL16 path).
inline uint64_t defaultLl16Threshold(size_t numQps = 1) {
  const int64_t envVal = env()->gpunetioLl16Threshold;
  if (envVal >= 0) return static_cast<uint64_t>(envVal);
  return numQps > 1 ? kDefaultMultiQpLl16Threshold : kDefaultSingleQpLl16Threshold;
}

/// Resolve the default per-QP LL16 payload threshold in bytes for a `numQps`-QP transfer group.
/// Divides `defaultLl16Threshold(numQps)` evenly across `numQps` (or returns it directly when `numQps <= 1`).
/// @param numQps Number of QPs participating in the transfer group (default: 1).
/// @return Per-QP threshold in bytes (0 disables the LL16 path).
inline uint64_t defaultPerQpLl16Threshold(size_t numQps = 1) {
  const uint64_t groupThreshold = defaultLl16Threshold(numQps);
  return numQps > 1 ? (groupThreshold / static_cast<uint64_t>(numQps)) : groupThreshold;
}

/// Host-side owner for a hybrid LL16 + M6 coalesced-DUMP Data Direct visibility port channel.
///
/// Combines a zero-copy `DeviceNoAtomic` data `PortChannel` with an optional bounded registered `LL16Packet`
/// scratch ring and persistent GPU ring/epoch state. Keep the channel, data buffers, and scratch buffers alive
/// while kernels use the extracted `DeviceHandle`.
class HybridPortChannel {
 public:
  /// Device-side handle type.
  using DeviceHandle = HybridPortChannelDeviceHandle;

  /// Compute the required byte size of the contiguous bidirectional LL16 scratch buffer.
  /// @param maxLl16Bytes Maximum payload size in bytes routed over LL16 (0 returns 0).
  /// @param numSlots Number of ring slots per direction (must be >= 2 when `maxLl16Bytes > 0`).
  /// @return Required scratch buffer size in bytes.
  static size_t scratchBufferBytes(uint64_t maxLl16Bytes, uint32_t numSlots = kDefaultLl16RingSlots) {
    return static_cast<size_t>(HybridPortChannelDeviceHandle::scratchBufferBytes(maxLl16Bytes, numSlots));
  }

  /// Allocate and zero-initialize a contiguous GPU scratch buffer sized for `maxLl16Bytes` and `numSlots`.
  /// @param maxLl16Bytes Maximum payload size in bytes routed over LL16.
  /// @param numSlots Number of ring slots per direction.
  /// @return Shared pointer to the zero-initialized GPU scratch buffer (null if `maxLl16Bytes == 0`).
  static std::shared_ptr<LL16Packet> allocateScratchBuffer(uint64_t maxLl16Bytes,
                                                           uint32_t numSlots = kDefaultLl16RingSlots) {
    if (maxLl16Bytes == 0 || numSlots == 0) return nullptr;
    validateScratchSizing(maxLl16Bytes, numSlots);
    const size_t bytes = scratchBufferBytes(maxLl16Bytes, numSlots);
    const size_t count = bytes / sizeof(LL16Packet);
    return GpuBuffer<LL16Packet>(count).memory();
  }

  /// Construct an unassigned channel.
  HybridPortChannel() = default;

  /// Construct a hybrid channel bound to a `PortDevice2DeviceSemaphore`, data regions, and optional LL16 scratch
  /// regions.
  /// @param semaphore Device-mode semaphore for a `DeviceNoAtomic` connection.
  /// @param remoteDataMem Remote peer's registered data memory region.
  /// @param localDataMem Local registered data memory region (also used as `localDstData` if `localDstData ==
  /// nullptr`).
  /// @param remoteScratchMem Remote peer's registered LL16 scratch memory (may be empty if `thresholdBytes == 0`).
  /// @param localScratchMem Local zero-initialized registered LL16 scratch memory (may be empty if `thresholdBytes ==
  /// 0`).
  /// @param thresholdBytes Maximum payload bytes routed over LL16 (0 forces M6 bulk path for all sizes).
  /// @param numSlots Number of ring slots per direction (must be >= 2 when `thresholdBytes > 0`).
  /// @param localDstData Optional separate local receive data base pointer (defaults to `localDataMem.data()`).
  HybridPortChannel(std::shared_ptr<PortDevice2DeviceSemaphore> semaphore, RegisteredMemory remoteDataMem,
                    RegisteredMemory localDataMem, RegisteredMemory remoteScratchMem, RegisteredMemory localScratchMem,
                    uint64_t thresholdBytes, uint32_t numSlots = kDefaultLl16RingSlots, void* localDstData = nullptr)
      : dataChannel_(semaphore, remoteDataMem, localDataMem),
        localSrcData_(static_cast<uint8_t*>(localDataMem.data())),
        localDstData_(localDstData ? static_cast<uint8_t*>(localDstData) : static_cast<uint8_t*>(localDataMem.data())),
        thresholdBytes_(thresholdBytes),
        numSlots_(numSlots) {
    if (thresholdBytes_ > 0) {
      if (numSlots_ < 2U) {
        throw Error("HybridPortChannel requires at least 2 LL16 ring slots when thresholdBytes > 0",
                    ErrorCode::InvalidUsage);
      }
      const uint64_t sp = validateScratchSizing(thresholdBytes_, numSlots_);
      const size_t reqBytes = scratchBufferBytes(thresholdBytes_, numSlots_);
      if (localScratchMem.size() < reqBytes || remoteScratchMem.size() < reqBytes) {
        throw Error("HybridPortChannel LL16 scratch RegisteredMemory is smaller than required ring size",
                    ErrorCode::InvalidUsage);
      }
      if (reinterpret_cast<uintptr_t>(localScratchMem.data()) % alignof(LL16Packet) != 0) {
        throw Error("HybridPortChannel LL16 scratch RegisteredMemory must be aligned to alignof(LL16Packet)",
                    ErrorCode::InvalidUsage);
      }
      localSendScratch_ = static_cast<LL16Packet*>(localScratchMem.data());
      scratchChannel_ = PortChannel(std::move(semaphore), std::move(remoteScratchMem), std::move(localScratchMem));
      slotPackets_ = static_cast<uint32_t>(sp);
      slotPayloadBytes_ = sp * sizeof(uint64_t);
      halfRingPackets_ = HybridPortChannelDeviceHandle::halfRingPackets(thresholdBytes_, numSlots_);
      localRecvScratch_ = localSendScratch_ + halfRingPackets_;

      state_ = GpuBuffer<HybridPortChannelState>(1).memory();
      HybridPortChannelState initState{};
      initState.sendSeq = 0;
      initState.recvSeq = 0;
      initState.cachedAck = 0;
      initState.sendFlag = 1U;
      initState.recvFlag = 1U;
      initState.ackFlag = 1U;
      initState.reserved = 0U;
      mscclpp::gpuMemcpy(state_.get(), &initState, 1, cudaMemcpyHostToDevice);
    }
  }

  /// Extract a non-owning GPU handle for kernel execution.
  DeviceHandle deviceHandle() const {
    DeviceHandle h{};
    h.dataChannel_ = dataChannel_.deviceHandle<PortChannelBackend::DeviceNoAtomic>();
    h.localSrcData_ = localSrcData_;
    h.localDstData_ = localDstData_;
    h.thresholdBytes_ = thresholdBytes_;
    if (thresholdBytes_ > 0) {
      auto scratchHandle = scratchChannel_.deviceHandle<PortChannelBackend::DeviceNoAtomic>();
      h.remoteScratchMemory_ = scratchHandle.dstMemory_;
      h.localScratchMemory_ = scratchHandle.srcMemory_;
      h.localSendScratch_ = localSendScratch_;
      h.localRecvScratch_ = localRecvScratch_;
      h.state_ = state_.get();
      h.slotPayloadBytes_ = slotPayloadBytes_;
      h.halfRingBytes_ = halfRingPackets_ * sizeof(LL16Packet);
      h.numSlots_ = numSlots_;
      h.slotPackets_ = slotPackets_;
      h.creditBatch_ = numSlots_ >= 2U ? (numSlots_ / 2U) : 1U;
    }
    return h;
  }

  /// Configured LL16 payload threshold in bytes.
  uint64_t thresholdBytes() const { return thresholdBytes_; }

  /// Number of LL16 ring slots per direction.
  uint32_t numSlots() const { return numSlots_; }

  /// Device pointer to the persistent ring/epoch state (null when `thresholdBytes == 0`).
  HybridPortChannelState* statePtr() const { return state_.get(); }

 private:
  static uint64_t validateScratchSizing(uint64_t maxLl16Bytes, uint32_t numSlots) {
    const uint64_t sp = HybridPortChannelDeviceHandle::slotPacketsForCapacity(maxLl16Bytes);
    constexpr uint64_t kMaxSlotPackets = 0x7fffffffULL / sizeof(LL16Packet);
    if (sp == 0 || sp > kMaxSlotPackets) {
      throw Error("HybridPortChannel LL16 slot packet count exceeds single-WR capacity", ErrorCode::InvalidUsage);
    }
    const uint64_t maxSlots =
        (static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / (2ULL * sizeof(LL16Packet)) - 1ULL) / sp;
    if (static_cast<uint64_t>(numSlots) > maxSlots) {
      throw Error("HybridPortChannel LL16 scratch ring size overflows size_t", ErrorCode::InvalidUsage);
    }
    return sp;
  }

  PortChannel dataChannel_;
  PortChannel scratchChannel_;
  std::shared_ptr<HybridPortChannelState> state_;
  LL16Packet* localSendScratch_ = nullptr;
  LL16Packet* localRecvScratch_ = nullptr;
  uint8_t* localSrcData_ = nullptr;
  uint8_t* localDstData_ = nullptr;
  uint64_t thresholdBytes_ = 0;
  uint64_t slotPayloadBytes_ = 0;
  uint64_t halfRingPackets_ = 0;
  uint32_t numSlots_ = 0;
  uint32_t slotPackets_ = 0;
};

}  // namespace mscclpp

#endif  // MSCCLPP_HYBRID_PORT_CHANNEL_HPP_
