// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_COMMON_MRC_LL16_RING_CUH_
#define MSCCLPP_EP_COMMON_MRC_LL16_RING_CUH_

#include <cstddef>
#include <cstdint>
#include <mscclpp/concurrency_device.hpp>
#include <mscclpp/packet_device.hpp>
#include <mscclpp/port_channel_device.hpp>
#include <utility>

namespace mscclpp::ep {

/// Default Explicit-visibility LL16 threshold in bytes for EP (24 KiB):
/// with 4-warp (128-thread) cooperative pack/unpack, LL16 eliminates Explicit DUMP in both
/// Dispatch and Combine for small token frames up to d=7168, t=1 (~14-15 KiB) while keeping
/// larger batches on zero-copy M6 BlueFlame.
inline constexpr uint64_t EpDefaultLl16ThresholdBytes = 24576ULL;

/// Default number of slots in each half of the EP LL16 scratch ring (16 slots -> credit ACK every 8 receives).
inline constexpr uint32_t EpLl16RingDefaultSlots = 16U;

/// Persistent per-peer device state for EP's internal LL16 scratch ring.
/// Accessed exclusively by the QP owner thread (or coordinated via cooperative barriers).
struct alignas(64) MrcLl16RingState {
  uint64_t sendSeq;    ///< Cumulative number of LL16 sends posted.
  uint64_t recvSeq;    ///< Cumulative number of LL16 receives completed.
  uint64_t cachedAck;  ///< Latest peer-consumed receive count observed by sender.
  uint32_t sendFlag;   ///< Next non-zero LL16 epoch flag for sending (starts at 1).
  uint32_t recvFlag;   ///< Next non-zero LL16 epoch flag expected on receive (starts at 1).
  uint32_t ackFlag;    ///< Next non-zero LL16 epoch flag for inline credit ACKs (starts at 1).
  uint32_t reserved;   ///< Padding to 64-byte alignment.
};

static_assert(sizeof(MrcLl16RingState) == 64, "MrcLl16RingState must be 64-byte aligned and sized");

/// Internal EP LL16 scratch ring built directly on `PortChannelDeviceHandle<DeviceNoAtomic>`
/// packet primitives (`putPackets`, `unpackPacket`, `unpackPackets`, `putInlinePacket`).
///
/// The bound `scratchChannel_` connects a contiguous registered bidirectional `LL16Packet`
/// scratch buffer with layout `[ack, slot 0, ..., slot N-1]` for the local send half followed
/// by `[ack, slot 0, ..., slot N-1]` for the local receive half.
struct MrcLl16RingDeviceHandle {
  using ScratchChannel = mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::DeviceNoAtomic>;
  using Concurrency = ScratchChannel::Concurrency;

  ScratchChannel scratchChannel_{};         ///< DeviceNoAtomic channel bound to bidirectional LL16 scratch MRs.
  LL16Packet* localRecvScratch_ = nullptr;  ///< Local receive half: [ack, slots...].
  uint8_t* localSrcData_ = nullptr;         ///< Local symmetric buffer base for outgoing payload reads.
  uint8_t* localDstData_ = nullptr;         ///< Local symmetric buffer base for incoming payload writes.
  MrcLl16RingState* state_ = nullptr;       ///< Persistent ring/epoch state.
  uint64_t thresholdBytes_ = 0;             ///< Maximum payload bytes routed over LL16 (0 disables).
  uint64_t slotPayloadBytes_ = 0;           ///< Maximum payload bytes per ring slot.
  uint64_t halfRingBytes_ = 0;              ///< Byte offset of receive half in scratch buffer.
  uint32_t numSlots_ = 0;                   ///< Number of slots in each ring half.
  uint32_t slotPackets_ = 0;                ///< Number of LL16Packets per slot.
  uint32_t creditBatch_ = 1;                ///< Receives between inline credit ACKs.

  MSCCLPP_HOST_DEVICE_INLINE static constexpr uint64_t slotPacketsForCapacity(uint64_t maxPayloadBytes) {
    return maxPayloadBytes == 0 ? 0ULL : ScratchChannel::packetsForPayload<LL16Packet>(maxPayloadBytes);
  }

  MSCCLPP_HOST_DEVICE_INLINE static constexpr uint64_t halfRingPackets(uint64_t maxPayloadBytes,
                                                                       uint32_t numSlots = EpLl16RingDefaultSlots) {
    if (maxPayloadBytes == 0 || numSlots == 0) return 0ULL;
    return 1ULL + static_cast<uint64_t>(numSlots) * slotPacketsForCapacity(maxPayloadBytes);
  }

  MSCCLPP_HOST_DEVICE_INLINE static constexpr uint64_t scratchBufferBytes(uint64_t maxPayloadBytes,
                                                                          uint32_t numSlots = EpLl16RingDefaultSlots) {
    return 2ULL * halfRingPackets(maxPayloadBytes, numSlots) * sizeof(LL16Packet);
  }

  MSCCLPP_HOST_DEVICE_INLINE static MrcLl16RingDeviceHandle make(ScratchChannel scratchChannel,
                                                                 LL16Packet* localSendScratch, uint8_t* localSrcData,
                                                                 uint8_t* localDstData, MrcLl16RingState* state,
                                                                 uint64_t thresholdBytes,
                                                                 uint32_t numSlots = EpLl16RingDefaultSlots) {
    MrcLl16RingDeviceHandle h{};
    h.scratchChannel_ = scratchChannel;
    h.localSrcData_ = localSrcData;
    h.localDstData_ = localDstData;
    h.state_ = state;
    if (thresholdBytes > 0 && numSlots >= 2U) {
      h.thresholdBytes_ = thresholdBytes;
      const uint64_t sp = slotPacketsForCapacity(thresholdBytes);
      const uint64_t halfPkts = halfRingPackets(thresholdBytes, numSlots);
      h.localRecvScratch_ = localSendScratch + halfPkts;
      h.slotPayloadBytes_ = thresholdBytes;
      h.halfRingBytes_ = halfPkts * sizeof(LL16Packet);
      h.numSlots_ = numSlots;
      h.slotPackets_ = static_cast<uint32_t>(sp);
      h.creditBatch_ = numSlots / 2U > 0U ? numSlots / 2U : 1U;
    }
    return h;
  }

  MSCCLPP_HOST_DEVICE_INLINE bool useLl16(uint64_t size) const {
    return thresholdBytes_ > 0 && size <= thresholdBytes_ && size <= slotPayloadBytes_;
  }

  MSCCLPP_HOST_DEVICE_INLINE uint64_t slotOffsetBytes(uint32_t slot) const {
    return (1ULL + static_cast<uint64_t>(slot) * slotPackets_) * sizeof(LL16Packet);
  }

#if defined(MSCCLPP_DEVICE_COMPILE)
#if defined(MSCCLPP_DEVICE_CUDA)
#define MSCCLPP_EP_LL16_NOINLINE __device__ __noinline__
#else
#define MSCCLPP_EP_LL16_NOINLINE MSCCLPP_DEVICE_INLINE
#endif

  /// Outlined cooperative multi-thread LL16 send using `PortChannelDeviceHandle::putPackets`.
  /// Outlining (`__noinline__`) isolates LL16 pack/post register pressure from caller kernels (C2).
  template <typename SyncFn>
  MSCCLPP_EP_LL16_NOINLINE void putLl16Cooperative(uint64_t srcOffset, uint64_t size, uint32_t workerId,
                                                   uint32_t numWorkers, SyncFn&& sync,
                                                   int64_t maxSpinCount = 100000000) {
    const uint64_t seq = state_->sendSeq;
    const uint32_t flag = state_->sendFlag;
    if (workerId == 0U) waitSendCredit(seq, maxSpinCount);
    sync();
    const uint32_t slot = static_cast<uint32_t>(seq % numSlots_);
    if (workerId == 0U) {
      state_->sendSeq = seq + 1ULL;
      state_->sendFlag = ScratchChannel::nextPacketFlag(flag);
    }
    const uint64_t localOff = slotOffsetBytes(slot);
    scratchChannel_.putPackets<LL16Packet, Concurrency::Exclusive>(halfRingBytes_ + localOff, localOff,
                                                                   localSrcData_ + srcOffset, size, workerId,
                                                                   numWorkers, flag, std::forward<SyncFn>(sync));
  }

  /// Poll a single 8-byte LL16 packet (`packetIndex`) in the current receive slot until its epoch flag
  /// matches `state_->recvFlag`, without advancing the ring's receive sequence or epoch state.
  MSCCLPP_DEVICE_INLINE uint2 peekLl16RecvPacket(uint32_t packetIndex, int64_t maxSpinCount = 100000000) {
    const uint64_t seq = state_->recvSeq;
    const uint32_t flag = state_->recvFlag;
    const uint32_t slot = static_cast<uint32_t>(seq % numSlots_);
    return scratchChannel_.unpackPacket<LL16Packet>(recvSlotPtr(slot), packetIndex, flag, maxSpinCount);
  }

  /// Outlined cooperative multi-thread LL16 receive without sending the credit ACK yet,
  /// allowing callers to publish completion signals before running `finishRecvAndAck()`.
  template <typename SyncFn>
  MSCCLPP_EP_LL16_NOINLINE void recvLl16UnpackCooperative(uint64_t dstOffset, uint64_t size, uint32_t workerId,
                                                          uint32_t numWorkers, SyncFn&& sync,
                                                          int64_t maxSpinCount = 100000000) {
    const uint64_t seq = state_->recvSeq;
    const uint32_t flag = state_->recvFlag;
    const uint32_t slot = static_cast<uint32_t>(seq % numSlots_);
    scratchChannel_.unpackPackets<LL16Packet>(localRecvScratch_, slotOffsetBytes(slot), localDstData_ + dstOffset, size,
                                              workerId, numWorkers, flag, maxSpinCount);
    sync();
  }

  /// Advance receive sequence/epoch and post a batched inline credit ACK when due.
  /// Must be called by worker 0 after `recvLl16UnpackCooperative()`.
  MSCCLPP_DEVICE_INLINE void finishRecvAndAck() { advanceRecvAndAck(state_->recvSeq, state_->recvFlag); }

  /// Outlined cooperative multi-thread LL16 receive using `PortChannelDeviceHandle::unpackPackets`
  /// and batched inline BlueFlame credit ACKs via `PortChannelDeviceHandle::putInlinePacket`.
  template <typename SyncFn>
  MSCCLPP_EP_LL16_NOINLINE void recvLl16Cooperative(uint64_t dstOffset, uint64_t size, uint32_t workerId,
                                                    uint32_t numWorkers, SyncFn&& sync,
                                                    int64_t maxSpinCount = 100000000) {
    const uint64_t seq = state_->recvSeq;
    const uint32_t flag = state_->recvFlag;
    const uint32_t slot = static_cast<uint32_t>(seq % numSlots_);
    scratchChannel_.unpackPackets<LL16Packet>(localRecvScratch_, slotOffsetBytes(slot), localDstData_ + dstOffset, size,
                                              workerId, numWorkers, flag, maxSpinCount);
    sync();
    if (workerId == 0U) {
      advanceRecvAndAck(seq, flag);
    }
    sync();
  }

#undef MSCCLPP_EP_LL16_NOINLINE

 private:
  MSCCLPP_DEVICE_INLINE const LL16Packet* recvSlotPtr(uint32_t slot) const {
    return localRecvScratch_ + 1ULL + static_cast<uint64_t>(slot) * slotPackets_;
  }

  MSCCLPP_DEVICE_INLINE bool readAckPacket(uint64_t& consumedOut) const {
    const LL16Packet* ackPkt = localRecvScratch_;
#if defined(MSCCLPP_DEVICE_CUDA)
    uint32_t d1, f1, d2, f2;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d1), "=r"(f1), "=r"(d2), "=r"(f2)
                 : "l"(&ackPkt->raw_));
    if (f1 == 0U || f1 != f2) return false;
    consumedOut = static_cast<uint64_t>(d1) | (static_cast<uint64_t>(d2) << 32);
    return true;
#else
    ulonglong2 reg;
    reg.x = atomicLoad(&(const_cast<LL16Packet*>(ackPkt)->raw_.x), memoryOrderRelaxed);
    reg.y = atomicLoad(&(const_cast<LL16Packet*>(ackPkt)->raw_.y), memoryOrderRelaxed);
    const uint4* ptr = reinterpret_cast<const uint4*>(&reg);
    if (ptr->y == 0U || ptr->y != ptr->w) return false;
    consumedOut = static_cast<uint64_t>(ptr->x) | (static_cast<uint64_t>(ptr->z) << 32);
    return true;
#endif
  }

  MSCCLPP_DEVICE_INLINE void waitSendCredit(uint64_t seq, [[maybe_unused]] int64_t maxSpinCount) {
    if (seq - state_->cachedAck < numSlots_) return;
    uint64_t consumed = state_->cachedAck;
    POLL_MAYBE_JAILBREAK((!readAckPacket(consumed) || (seq - consumed >= numSlots_)), maxSpinCount);
    state_->cachedAck = consumed;
  }

  MSCCLPP_DEVICE_INLINE void advanceRecvAndAck(uint64_t seq, uint32_t flag) {
    const uint64_t nextRecv = seq + 1ULL;
    state_->recvSeq = nextRecv;
    state_->recvFlag = ScratchChannel::nextPacketFlag(flag);
    if ((nextRecv % creditBatch_) == 0ULL) {
      const uint32_t aFlag = state_->ackFlag;
      state_->ackFlag = ScratchChannel::nextPacketFlag(aFlag);
      const uint2 ackPayload = make_uint2(static_cast<uint32_t>(nextRecv), static_cast<uint32_t>(nextRecv >> 32));
      scratchChannel_.putInlinePacket<LL16Packet, Concurrency::Exclusive>(halfRingBytes_, ackPayload, aFlag);
    }
  }
#endif  // defined(MSCCLPP_DEVICE_COMPILE)
};

}  // namespace mscclpp::ep

#endif  // MSCCLPP_EP_COMMON_MRC_LL16_RING_CUH_
