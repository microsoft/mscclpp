// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_HYBRID_PORT_CHANNEL_DEVICE_HPP_
#define MSCCLPP_HYBRID_PORT_CHANNEL_DEVICE_HPP_

#include <cstddef>
#include <cstdint>

#include "assert_device.hpp"
#include "packet_device.hpp"
#include "port_channel_device.hpp"

namespace mscclpp {

/// Persistent per-channel device state for the LL16 ring in HybridPortChannel.
/// Accessed exclusively by the QP owner thread (or coordinated via cooperative barriers).
struct alignas(64) HybridPortChannelState {
  uint64_t sendSeq;    ///< Cumulative number of LL16 sends posted.
  uint64_t recvSeq;    ///< Cumulative number of LL16 receives completed.
  uint64_t cachedAck;  ///< Latest peer-consumed receive count observed by sender.
  uint32_t sendFlag;   ///< Next non-zero LL16 epoch flag for sending (starts at 1).
  uint32_t recvFlag;   ///< Next non-zero LL16 epoch flag expected on receive (starts at 1).
  uint32_t ackFlag;    ///< Next non-zero LL16 epoch flag for inline credit acknowledgments (starts at 1).
  uint32_t reserved;   ///< Padding to 64-byte alignment.
};

/// Non-owning GPU handle for a hybrid LL16 + M6 coalesced-DUMP Data Direct visibility port channel.
///
/// Transfers with `size <= thresholdBytes_` use a bounded registered LL16 scratch ring (8 B payload + 8 B inline
/// epoch flag per 16 B word) with plain RDMA WRITE (`put`, 0 RQ CQE, 0 DUMP, MRC OOO + PCIe RO=1 safe) and batched
/// inline BlueFlame credit acknowledgments for safe slot reuse. Transfers with `size > thresholdBytes_` use zero-copy
/// `putWithSignal` (`WRITE_WITH_IMM`) + M6 coalesced fast `DUMP` (`wait` / `waitWithoutFlush` +
/// `completeReceiveVisibility`).
struct HybridPortChannelDeviceHandle {
  /// Caller concurrency scope; inherits Exclusive ownership from DeviceNoAtomic.
  using Concurrency = BasePortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic>::Concurrency;

  PortChannelDeviceHandle<PortChannelBackend::DeviceNoAtomic> dataChannel_{};  ///< Bulk zero-copy data channel.
  DeviceMemoryHandle remoteScratchMemory_{};                                   ///< Remote peer's LL16 scratch MR.
  DeviceMemoryHandle localScratchMemory_{};                                    ///< Local LL16 scratch MR.
  LL16Packet* localSendScratch_ = nullptr;                                     ///< Local send half: [ack, slots...].
  LL16Packet* localRecvScratch_ = nullptr;                                     ///< Local recv half: [ack, slots...].
  uint8_t* localSrcData_ = nullptr;                                            ///< Local source data base pointer.
  uint8_t* localDstData_ = nullptr;                                            ///< Local destination data base pointer.
  HybridPortChannelState* state_ = nullptr;                                    ///< Persistent ring/epoch state.
  uint64_t thresholdBytes_ = 0;                                                ///< Default LL16 size threshold.
  uint64_t slotPayloadBytes_ = 0;                                              ///< Max payload bytes per ring slot.
  uint64_t halfRingBytes_ = 0;                                                 ///< Byte offset of recv half in scratch.
  uint32_t numSlots_ = 0;                                                      ///< Number of slots in each ring half.
  uint32_t slotPackets_ = 0;                                                   ///< Number of LL16Packets per slot.
  uint32_t creditBatch_ = 1;                                                   ///< Receives between credit acks.

  /// Advance a non-zero 32-bit LL16 epoch flag, wrapping 0xffffffff -> 1 (never 0).
  MSCCLPP_HOST_DEVICE_INLINE static uint32_t nextFlag(uint32_t flag) {
    const uint32_t next = flag + 1U;
    return next == 0U ? 1U : next;
  }

  /// Number of LL16 packets required to transfer `payloadBytes` (at least 1 for 0-byte synchronization).
  MSCCLPP_HOST_DEVICE_INLINE static uint64_t packetsForPayload(uint64_t payloadBytes) {
    return payloadBytes == 0 ? 1ULL : ((payloadBytes + 7ULL) >> 3);
  }

  /// Number of LL16 packets per slot for a given maximum LL16 payload capacity.
  MSCCLPP_HOST_DEVICE_INLINE static uint64_t slotPacketsForCapacity(uint64_t maxPayloadBytes) {
    return maxPayloadBytes == 0 ? 0ULL : packetsForPayload(maxPayloadBytes);
  }

  /// Number of LL16 packets in one half (send or recv) of the scratch ring, including the 16 B ack slot.
  MSCCLPP_HOST_DEVICE_INLINE static uint64_t halfRingPackets(uint64_t maxPayloadBytes, uint32_t numSlots) {
    if (maxPayloadBytes == 0 || numSlots == 0) return 0ULL;
    return 1ULL + static_cast<uint64_t>(numSlots) * slotPacketsForCapacity(maxPayloadBytes);
  }

  /// Total byte size of the contiguous bidirectional LL16 scratch buffer (send half + recv half).
  MSCCLPP_HOST_DEVICE_INLINE static uint64_t scratchBufferBytes(uint64_t maxPayloadBytes, uint32_t numSlots) {
    return 2ULL * halfRingPackets(maxPayloadBytes, numSlots) * sizeof(LL16Packet);
  }

  /// Returns true if `size` should use the LL16 path under the configured channel threshold.
  MSCCLPP_HOST_DEVICE_INLINE bool useLl16(uint64_t size) const {
    return thresholdBytes_ > 0 && size <= thresholdBytes_ && size <= slotPayloadBytes_;
  }

  /// Returns true if `size` should use the LL16 path under an explicit per-call threshold override.
  MSCCLPP_HOST_DEVICE_INLINE bool useLl16(uint64_t size, uint64_t thresholdOverride) const {
    return thresholdOverride > 0 && size <= thresholdOverride && size <= slotPayloadBytes_;
  }

#if defined(MSCCLPP_DEVICE_COMPILE)
  /// Single-thread hybrid send from `localSrcData_ + srcOffset` to remote `dstOffset`.
  /// Uses LL16 when `size <= thresholdBytes_`, otherwise zero-copy `putWithSignal`.
  MSCCLPP_DEVICE_INLINE void put(uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                 int64_t maxSpinCount = 100000000) {
    putWithThreshold(dstOffset, srcOffset, size, thresholdBytes_, maxSpinCount);
  }

  /// Single-thread hybrid send with common offset.
  MSCCLPP_DEVICE_INLINE void put(uint64_t offset, uint64_t size, int64_t maxSpinCount = 100000000) {
    put(offset, offset, size, maxSpinCount);
  }

  /// Single-thread hybrid send with explicit per-call LL16 threshold override.
  MSCCLPP_DEVICE_INLINE void putWithThreshold(uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                              uint64_t thresholdOverride, int64_t maxSpinCount = 100000000) {
    if (useLl16(size, thresholdOverride)) {
      const uint64_t seq = state_->sendSeq;
      const uint32_t flag = state_->sendFlag;
      waitSendCredit(seq, maxSpinCount);
      const uint32_t slot = static_cast<uint32_t>(seq % numSlots_);
      LL16Packet* slotPtr = sendSlotPtr(slot);
      packRange(slotPtr, localSrcData_ + srcOffset, size, flag, /*workerId=*/0, /*numWorkers=*/1);
      state_->sendSeq = seq + 1;
      state_->sendFlag = nextFlag(flag);
      postLl16Put(slot, static_cast<uint32_t>(packetsForPayload(size)));
    } else {
      dataChannel_.putWithSignal(dstOffset, srcOffset, size);
    }
  }

  /// Single-thread hybrid receive into `localDstData_ + dstOffset`.
  /// Uses LL16 inline flag polling + unpack when `size <= thresholdBytes_`, otherwise M6 `wait()`.
  MSCCLPP_DEVICE_INLINE void recv(uint64_t dstOffset, uint64_t size, int64_t maxSpinCount = 100000000) {
    if (recvWithoutFlushWithThreshold(dstOffset, size, thresholdBytes_, maxSpinCount)) {
      dataChannel_.completeReceiveVisibility();
    }
  }

  /// Single-thread hybrid receive without flushing M6 bulk visibility (for multi-QP wave coalescing).
  /// @return true if the caller must invoke `completeReceiveVisibility()` before reading bulk payload.
  MSCCLPP_DEVICE_INLINE bool recvWithoutFlush(uint64_t dstOffset, uint64_t size, int64_t maxSpinCount = 100000000) {
    return recvWithoutFlushWithThreshold(dstOffset, size, thresholdBytes_, maxSpinCount);
  }

  /// Single-thread hybrid receive without flushing M6 visibility, with per-call threshold override.
  MSCCLPP_DEVICE_INLINE bool recvWithoutFlushWithThreshold(uint64_t dstOffset, uint64_t size,
                                                           uint64_t thresholdOverride,
                                                           int64_t maxSpinCount = 100000000) {
    if (useLl16(size, thresholdOverride)) {
      const uint64_t seq = state_->recvSeq;
      const uint32_t flag = state_->recvFlag;
      const uint32_t slot = static_cast<uint32_t>(seq % numSlots_);
      unpackRange(recvSlotPtr(slot), localDstData_ + dstOffset, size, flag, /*workerId=*/0, /*numWorkers=*/1,
                  maxSpinCount);
      advanceRecvAndAck(seq, flag);
      return false;
    }
    return dataChannel_.waitWithoutFlush(maxSpinCount);
  }

  /// Cooperative multi-thread hybrid send using a caller-supplied barrier `sync()`.
  /// Worker 0 (`workerId == 0`) is the exclusive QP owner.
  /// @note On the bulk path (`!useLl16`), `sync()` is not invoked before worker 0 posts `putWithSignal()`; callers
  /// must ensure all writes to `localSrcData_` are visible to worker 0 before calling `putCooperative*()`.
  template <typename SyncFn>
  MSCCLPP_DEVICE_INLINE void putCooperative(uint64_t dstOffset, uint64_t srcOffset, uint64_t size, uint32_t workerId,
                                            uint32_t numWorkers, SyncFn&& sync, int64_t maxSpinCount = 100000000) {
    putCooperativeWithThreshold(dstOffset, srcOffset, size, thresholdBytes_, workerId, numWorkers, sync, maxSpinCount);
  }

  /// Cooperative multi-thread LL16-only send (caller has already verified `useLl16(size)`).
  /// Avoids instantiating the bulk `putWithSignal` branch in callers that manage their own bulk path.
  template <typename SyncFn>
  MSCCLPP_DEVICE_INLINE void putLl16Cooperative(uint64_t srcOffset, uint64_t size, uint32_t workerId,
                                                uint32_t numWorkers, SyncFn&& sync, int64_t maxSpinCount = 100000000) {
    const uint64_t seq = state_->sendSeq;
    const uint32_t flag = state_->sendFlag;
    if (workerId == 0) waitSendCredit(seq, maxSpinCount);
    sync();
    const uint32_t slot = static_cast<uint32_t>(seq % numSlots_);
    packRange(sendSlotPtr(slot), localSrcData_ + srcOffset, size, flag, workerId, numWorkers);
    if (workerId == 0) {
      state_->sendSeq = seq + 1;
      state_->sendFlag = nextFlag(flag);
    }
    sync();
    if (workerId == 0) {
      postLl16Put(slot, static_cast<uint32_t>(packetsForPayload(size)));
    }
  }

  /// Poll a single 8-byte LL16 packet (`packetIndex`) in the current receive slot until its epoch flag matches
  /// `state_->recvFlag`, without advancing the channel's receive sequence or epoch state.
  /// Intended for self-describing variable-length frames whose wire byte length is carried in a header packet,
  /// immediately followed by `recvLl16Cooperative(...)` for the discovered frame length.
  MSCCLPP_DEVICE_INLINE uint2 peekLl16RecvPacket(uint32_t packetIndex, int64_t maxSpinCount = 100000000) const {
    const uint64_t seq = state_->recvSeq;
    const uint32_t flag = state_->recvFlag;
    const uint32_t slot = static_cast<uint32_t>(seq % numSlots_);
    return recvSlotPtr(slot)[packetIndex].read(flag, maxSpinCount);
  }

  /// Cooperative multi-thread LL16-only receive (caller has already verified `useLl16(size)`).
  /// Avoids instantiating the bulk `waitWithoutFlush` branch in callers that manage their own bulk path.
  template <typename SyncFn>
  MSCCLPP_DEVICE_INLINE void recvLl16Cooperative(uint64_t dstOffset, uint64_t size, uint32_t workerId,
                                                 uint32_t numWorkers, SyncFn&& sync, int64_t maxSpinCount = 100000000) {
    const uint64_t seq = state_->recvSeq;
    const uint32_t flag = state_->recvFlag;
    const uint32_t slot = static_cast<uint32_t>(seq % numSlots_);
    unpackRange(recvSlotPtr(slot), localDstData_ + dstOffset, size, flag, workerId, numWorkers, maxSpinCount);
    sync();
    if (workerId == 0) {
      advanceRecvAndAck(seq, flag);
    }
    sync();
  }

  /// Cooperative multi-thread hybrid send with explicit per-call LL16 threshold override.
  /// @note On the bulk path (`!useLl16`), `sync()` is not invoked before worker 0 posts `putWithSignal()`; callers
  /// must ensure all writes to `localSrcData_` are visible to worker 0 before calling `putCooperative*()`.
  template <typename SyncFn>
  MSCCLPP_DEVICE_INLINE void putCooperativeWithThreshold(uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                                         uint64_t thresholdOverride, uint32_t workerId,
                                                         uint32_t numWorkers, SyncFn&& sync,
                                                         int64_t maxSpinCount = 100000000) {
    if (useLl16(size, thresholdOverride)) {
      putLl16Cooperative(srcOffset, size, workerId, numWorkers, sync, maxSpinCount);
    } else {
      if (workerId == 0) {
        dataChannel_.putWithSignal(dstOffset, srcOffset, size);
      }
    }
  }

  /// Cooperative multi-thread hybrid receive without flushing M6 visibility (for multi-QP wave coalescing).
  /// @return true on worker 0 if M6 bulk visibility flush is needed; false otherwise.
  template <typename SyncFn>
  MSCCLPP_DEVICE_INLINE bool recvCooperativeWithoutFlush(uint64_t dstOffset, uint64_t size, uint32_t workerId,
                                                         uint32_t numWorkers, SyncFn&& sync,
                                                         int64_t maxSpinCount = 100000000) {
    return recvCooperativeWithoutFlushWithThreshold(dstOffset, size, thresholdBytes_, workerId, numWorkers, sync,
                                                    maxSpinCount);
  }

  /// Cooperative multi-thread hybrid receive without flushing M6 visibility, with per-call threshold override.
  template <typename SyncFn>
  MSCCLPP_DEVICE_INLINE bool recvCooperativeWithoutFlushWithThreshold(uint64_t dstOffset, uint64_t size,
                                                                      uint64_t thresholdOverride, uint32_t workerId,
                                                                      uint32_t numWorkers, SyncFn&& sync,
                                                                      int64_t maxSpinCount = 100000000) {
    if (useLl16(size, thresholdOverride)) {
      recvLl16Cooperative(dstOffset, size, workerId, numWorkers, sync, maxSpinCount);
      return false;
    }
    bool needsFlush = false;
    if (workerId == 0) {
      needsFlush = dataChannel_.waitWithoutFlush(maxSpinCount);
    }
    return needsFlush;
  }

#if defined(MSCCLPP_DEVICE_CUDA)
  using WarpMask = unsigned;
  static constexpr WarpMask kFullWarpMask = 0xffffffffU;
  MSCCLPP_DEVICE_INLINE static void warpSync(WarpMask mask) { __syncwarp(mask); }
  MSCCLPP_DEVICE_INLINE static bool warpAny(WarpMask mask, bool pred) { return __any_sync(mask, pred) != 0; }
#else
  using WarpMask = uint64_t;
  static constexpr WarpMask kFullWarpMask = ~uint64_t{0};
  MSCCLPP_DEVICE_INLINE static void warpSync(WarpMask) { __builtin_amdgcn_wave_barrier(); }
  MSCCLPP_DEVICE_INLINE static bool warpAny(WarpMask, bool pred) { return __any(pred) != 0; }
#endif

  /// Warp/sub-warp cooperative hybrid send. Lane 0 of the group is the exclusive QP owner.
  MSCCLPP_DEVICE_INLINE void putWarp(uint64_t dstOffset, uint64_t srcOffset, uint64_t size, uint32_t lane,
                                     uint32_t groupSize, WarpMask mask, int64_t maxSpinCount = 100000000) {
    putCooperative(dstOffset, srcOffset, size, lane, groupSize, [mask]() { warpSync(mask); }, maxSpinCount);
  }

  /// Warp/sub-warp cooperative hybrid receive without flushing M6 visibility.
  MSCCLPP_DEVICE_INLINE bool recvWarpWithoutFlush(uint64_t dstOffset, uint64_t size, uint32_t lane, uint32_t groupSize,
                                                  WarpMask mask, int64_t maxSpinCount = 100000000) {
    return recvCooperativeWithoutFlush(dstOffset, size, lane, groupSize, [mask]() { warpSync(mask); }, maxSpinCount);
  }

  /// Warp/sub-warp cooperative hybrid receive with visibility completion.
  MSCCLPP_DEVICE_INLINE void recvWarp(uint64_t dstOffset, uint64_t size, uint32_t lane, uint32_t groupSize,
                                      WarpMask mask, int64_t maxSpinCount = 100000000) {
    const bool needsFlush = recvWarpWithoutFlush(dstOffset, size, lane, groupSize, mask, maxSpinCount);
    if (warpAny(mask, needsFlush)) {
      if (lane == 0) dataChannel_.completeReceiveVisibility(maxSpinCount);
      warpSync(mask);
    }
  }

  /// Block-cooperative hybrid send (1D block). Thread 0 is the exclusive QP owner.
  MSCCLPP_DEVICE_INLINE void putBlock(uint64_t dstOffset, uint64_t srcOffset, uint64_t size,
                                      int64_t maxSpinCount = 100000000) {
    putCooperative(dstOffset, srcOffset, size, threadIdx.x, blockDim.x, []() { __syncthreads(); }, maxSpinCount);
  }

  /// Block-cooperative hybrid receive without flushing M6 visibility (1D block).
  MSCCLPP_DEVICE_INLINE bool recvBlockWithoutFlush(uint64_t dstOffset, uint64_t size,
                                                   int64_t maxSpinCount = 100000000) {
    return recvCooperativeWithoutFlush(
        dstOffset, size, threadIdx.x, blockDim.x, []() { __syncthreads(); }, maxSpinCount);
  }

  /// Block-cooperative hybrid receive with visibility completion (1D block).
  MSCCLPP_DEVICE_INLINE void recvBlock(uint64_t dstOffset, uint64_t size, int64_t maxSpinCount = 100000000) {
    const bool needsFlush = recvBlockWithoutFlush(dstOffset, size, maxSpinCount);
    if (__syncthreads_or(needsFlush)) {
      if (threadIdx.x == 0) dataChannel_.completeReceiveVisibility(maxSpinCount);
      __syncthreads();
    }
  }

  /// Returns an opaque identifier for this channel's receive-visibility consistency domain,
  /// or `nullptr` if receive visibility is implicit.
  MSCCLPP_HOST_DEVICE_INLINE const void* consistencyDomain() const { return dataChannel_.consistencyDomain(); }

  /// Flush receive DMA visibility for M6 bulk payloads whose notifications were consumed without flush.
  MSCCLPP_DEVICE_INLINE void completeReceiveVisibility(int64_t maxSpinCount = 100000000) {
    dataChannel_.completeReceiveVisibility(maxSpinCount);
  }

  /// Wait for strict local completion of all posted sends on this QP.
  MSCCLPP_DEVICE_INLINE void flush(int64_t maxSpinCount = 100000000) { dataChannel_.flush(maxSpinCount); }

  /// Send a zero-payload signal on the underlying channel.
  MSCCLPP_DEVICE_INLINE void signal() { dataChannel_.signal(); }

  /// Wait for a signal on the underlying channel.
  MSCCLPP_DEVICE_INLINE void wait(int64_t maxSpinCount = 100000000) { dataChannel_.wait(maxSpinCount); }

 private:
  MSCCLPP_DEVICE_INLINE LL16Packet* sendSlotPtr(uint32_t slot) const {
    return localSendScratch_ + 1ULL + static_cast<uint64_t>(slot) * slotPackets_;
  }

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

  MSCCLPP_DEVICE_INLINE void postLl16Put(uint32_t slot, uint32_t numPackets) {
    const uint64_t localOff = (1ULL + static_cast<uint64_t>(slot) * slotPackets_) * sizeof(LL16Packet);
    const uint64_t remoteOff = halfRingBytes_ + localOff;
    const uint64_t wireBytes = static_cast<uint64_t>(numPackets) * sizeof(LL16Packet);
    dataChannel_.put<Concurrency::Exclusive>(remoteScratchMemory_, remoteOff, localScratchMemory_, localOff, wireBytes);
  }

  MSCCLPP_DEVICE_INLINE void advanceRecvAndAck(uint64_t seq, uint32_t flag) {
    const uint64_t nextRecv = seq + 1;
    state_->recvSeq = nextRecv;
    state_->recvFlag = nextFlag(flag);
    if ((nextRecv % creditBatch_) == 0) {
      const uint32_t aFlag = state_->ackFlag;
      state_->ackFlag = nextFlag(aFlag);
      localSendScratch_[0].write(static_cast<uint32_t>(nextRecv), static_cast<uint32_t>(nextRecv >> 32), aFlag);
      dataChannel_.put<Concurrency::Exclusive>(remoteScratchMemory_, halfRingBytes_, localScratchMemory_,
                                               /*srcOffset=*/0, sizeof(LL16Packet));
    }
  }

  MSCCLPP_DEVICE_INLINE static void storePacketRelaxed(LL16Packet* dst, uint32_t v1, uint32_t v2, uint32_t flag) {
    // Coalesced 16B store into local send scratch; postLl16Put()'s system-scope doorbell release
    // orders all worker stores before the NIC DMA reads localSendScratch_.
    *reinterpret_cast<uint4*>(dst) = make_uint4(v1, flag, v2, flag);
  }

#if defined(MSCCLPP_DEVICE_CUDA)
#define MSCCLPP_HYBRID_DEVICE_NOINLINE __device__ __noinline__
#else
#define MSCCLPP_HYBRID_DEVICE_NOINLINE MSCCLPP_DEVICE_INLINE
#endif

  MSCCLPP_HYBRID_DEVICE_NOINLINE static void packRange(LL16Packet* dstPkts, const uint8_t* srcBytes, uint64_t size,
                                                       uint32_t flag, uint32_t workerId, uint32_t numWorkers) {
    if (size == 0) {
      if (workerId == 0) storePacketRelaxed(&dstPkts[0], 0U, 0U, flag);
      return;
    }
    const uint32_t fullPackets = static_cast<uint32_t>(size >> 3);
    const bool aligned8 = (reinterpret_cast<uintptr_t>(srcBytes) & 7ULL) == 0;
    if (aligned8) {
      const uint2* srcU2 = reinterpret_cast<const uint2*>(srcBytes);
      const uint32_t stride4 = numWorkers * 4U;
      uint32_t p = workerId;
      for (; p + numWorkers * 3U < fullPackets; p += stride4) {
        const uint2 v0 = srcU2[p];
        const uint2 v1 = srcU2[p + numWorkers];
        const uint2 v2 = srcU2[p + numWorkers * 2U];
        const uint2 v3 = srcU2[p + numWorkers * 3U];
        storePacketRelaxed(&dstPkts[p], v0.x, v0.y, flag);
        storePacketRelaxed(&dstPkts[p + numWorkers], v1.x, v1.y, flag);
        storePacketRelaxed(&dstPkts[p + numWorkers * 2U], v2.x, v2.y, flag);
        storePacketRelaxed(&dstPkts[p + numWorkers * 3U], v3.x, v3.y, flag);
      }
      for (; p < fullPackets; p += numWorkers) {
        const uint2 val = srcU2[p];
        storePacketRelaxed(&dstPkts[p], val.x, val.y, flag);
      }
    } else {
      for (uint32_t p = workerId; p < fullPackets; p += numWorkers) {
        const uint8_t* s = srcBytes + static_cast<uint64_t>(p) * 8ULL;
        const uint32_t v1 = static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 8) |
                            (static_cast<uint32_t>(s[2]) << 16) | (static_cast<uint32_t>(s[3]) << 24);
        const uint32_t v2 = static_cast<uint32_t>(s[4]) | (static_cast<uint32_t>(s[5]) << 8) |
                            (static_cast<uint32_t>(s[6]) << 16) | (static_cast<uint32_t>(s[7]) << 24);
        storePacketRelaxed(&dstPkts[p], v1, v2, flag);
      }
    }
    const uint32_t tailBytes = static_cast<uint32_t>(size & 7ULL);
    if (tailBytes != 0U && workerId == 0) {
      const uint8_t* s = srcBytes + static_cast<uint64_t>(fullPackets) * 8ULL;
      uint32_t v1 = 0;
      uint32_t v2 = 0;
      for (uint32_t b = 0; b < tailBytes; ++b) {
        if (b < 4U) {
          v1 |= static_cast<uint32_t>(s[b]) << (b * 8U);
        } else {
          v2 |= static_cast<uint32_t>(s[b]) << ((b - 4U) * 8U);
        }
      }
      storePacketRelaxed(&dstPkts[fullPackets], v1, v2, flag);
    }
  }

  MSCCLPP_HYBRID_DEVICE_NOINLINE static void unpackRange(const LL16Packet* srcPkts, uint8_t* dstBytes, uint64_t size,
                                                         uint32_t flag, uint32_t workerId, uint32_t numWorkers,
                                                         int64_t maxSpinCount) {
    if (size == 0) {
      if (workerId == 0) (void)srcPkts[0].read(flag, maxSpinCount);
      return;
    }
    const uint32_t fullPackets = static_cast<uint32_t>(size >> 3);
    const bool aligned8 = (reinterpret_cast<uintptr_t>(dstBytes) & 7ULL) == 0;
    if (aligned8) {
      uint2* dstU2 = reinterpret_cast<uint2*>(dstBytes);
      const uint32_t stride4 = numWorkers * 4U;
      uint32_t p = workerId;
      for (; p + numWorkers * 3U < fullPackets; p += stride4) {
        const uint32_t p0 = p;
        const uint32_t p1 = p + numWorkers;
        const uint32_t p2 = p + numWorkers * 2U;
        const uint32_t p3 = p + numWorkers * 3U;
        uint2 v0, v1, v2, v3;
        // Issue 4 independent volatile 16B loads to expose memory-level parallelism on HBM polling.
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
      for (; p < fullPackets; p += numWorkers) {
        dstU2[p] = srcPkts[p].read(flag, maxSpinCount);
      }
    } else {
      for (uint32_t p = workerId; p < fullPackets; p += numWorkers) {
        const uint2 val = srcPkts[p].read(flag, maxSpinCount);
        uint8_t* d = dstBytes + static_cast<uint64_t>(p) * 8ULL;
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
    const uint32_t tailBytes = static_cast<uint32_t>(size & 7ULL);
    if (tailBytes != 0U && workerId == 0) {
      const uint2 val = srcPkts[fullPackets].read(flag, maxSpinCount);
      uint8_t* d = dstBytes + static_cast<uint64_t>(fullPackets) * 8ULL;
      for (uint32_t b = 0; b < tailBytes; ++b) {
        if (b < 4U) {
          d[b] = static_cast<uint8_t>(val.x >> (b * 8U));
        } else {
          d[b] = static_cast<uint8_t>(val.y >> ((b - 4U) * 8U));
        }
      }
    }
  }
#undef MSCCLPP_HYBRID_DEVICE_NOINLINE
#endif  // defined(MSCCLPP_DEVICE_COMPILE)
};

/// Receive visibility completion strategy for multi-peer hybrid collective waves.
enum class HybridReceiveMode : uint32_t {
  /// Issue an independent visibility flush on each peer channel as it completes.
  PerPeerWait = 0,
  /// Consume all peer notifications without flushing, then issue at most one shared `DUMP` per wave.
  CoalescedWave = 1,
};

#if defined(MSCCLPP_DEVICE_COMPILE)
/// Coalesce M6 receive visibility completion across multiple QPs participating in a warp wave.
/// Issues at most one shared `DUMP` if any QP took the bulk path (`needsFlush == true`).
/// @note All QPs in the warp wave must share `leaderChan`'s consistency domain (NIC/PD/port/GID).
MSCCLPP_DEVICE_INLINE void completeMultiQpReceiveVisibilityWarp(HybridPortChannelDeviceHandle& leaderChan,
                                                                bool needsFlush, bool isLeader,
                                                                HybridPortChannelDeviceHandle::WarpMask mask,
                                                                int64_t maxSpinCount = 100000000) {
  if (HybridPortChannelDeviceHandle::warpAny(mask, needsFlush)) {
    if (isLeader) leaderChan.completeReceiveVisibility(maxSpinCount);
    HybridPortChannelDeviceHandle::warpSync(mask);
  }
}

/// Coalesce M6 receive visibility completion across multiple QPs participating in a CTA wave.
/// Issues at most one shared `DUMP` if any QP took the bulk path (`needsFlush == true`).
/// @note All QPs in the CTA wave must share `leaderChan`'s consistency domain (NIC/PD/port/GID).
MSCCLPP_DEVICE_INLINE void completeMultiQpReceiveVisibilityBlock(HybridPortChannelDeviceHandle& leaderChan,
                                                                 bool needsFlush, bool isLeader,
                                                                 int64_t maxSpinCount = 100000000) {
  if (__syncthreads_or(needsFlush)) {
    if (isLeader) leaderChan.completeReceiveVisibility(maxSpinCount);
    __syncthreads();
  }
}

/// Coalesce M6 receive visibility completion across all distinct NIC consistency domains in `peerChans`.
/// Issues one `DUMP` per distinct non-implicit `consistencyDomain()` if any QP in the wave took the bulk path.
MSCCLPP_DEVICE_INLINE void completeMultiQpReceiveVisibilityBlock(HybridPortChannelDeviceHandle* peerChans, int numPeers,
                                                                 bool needsFlush, int64_t maxSpinCount = 100000000) {
  if (__syncthreads_or(needsFlush)) {
    if (threadIdx.x == 0) {
      for (int p = 0; p < numPeers; ++p) {
        const void* domain = peerChans[p].consistencyDomain();
        if (domain == nullptr) continue;
        bool seen = false;
        for (int q = 0; q < p; ++q) {
          if (peerChans[q].consistencyDomain() == domain) {
            seen = true;
            break;
          }
        }
        if (!seen) {
          peerChans[p].completeReceiveVisibility(maxSpinCount);
        }
      }
    }
    __syncthreads();
  }
}

/// Block-cooperative vectorized local copy used to overlap self-rank copies with remote RDMA flight.
MSCCLPP_DEVICE_INLINE void hybridCopyLocalBlock(uint8_t* dst, const uint8_t* src, uint64_t size) {
  if (size == 0 || dst == src) return;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0);
  if (aligned16) {
    const uint64_t vecCount = size >> 4;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    for (uint64_t i = threadIdx.x; i < vecCount; i += blockDim.x) {
      dst4[i] = src4[i];
    }
    const uint64_t tailStart = vecCount << 4;
    for (uint64_t i = tailStart + threadIdx.x; i < size; i += blockDim.x) {
      dst[i] = src[i];
    }
  } else {
    for (uint64_t i = threadIdx.x; i < size; i += blockDim.x) {
      dst[i] = src[i];
    }
  }
}

/// Execute one multi-peer AlltoAll / AlltoAllv wave across a CTA using HybridPortChannelDeviceHandles.
///
/// Assigns one warp per remote peer (striding if `numPeers > blockDim.x / 32`), posts all remote sends
/// (LL16 for `size <= threshold`, M6 zero-copy `putWithSignal` otherwise), overlaps the local self-rank copy
/// with remote network flight, and completes remote receives using either `HybridReceiveMode::CoalescedWave`
/// (at most one shared `DUMP` for the entire wave) or `HybridReceiveMode::PerPeerWait` (one `DUMP` per bulk peer).
///
/// @tparam Mode Receive visibility mode (`CoalescedWave` or `PerPeerWait`).
/// @param peerChans Array of `numPeers` remote peer hybrid channel handles.
/// @param numPeers Number of remote peers (`worldSize - 1`, must be >= 1).
/// @param sendDstOffsets Per-peer remote destination byte offsets (`numPeers` entries).
/// @param sendSrcOffsets Per-peer local source byte offsets (`numPeers` entries).
/// @param sendSizes Per-peer send byte sizes (`numPeers` entries).
/// @param recvDstOffsets Per-peer local receive destination byte offsets (`numPeers` entries).
/// @param recvSizes Per-peer receive byte sizes (`numPeers` entries).
/// @param selfDst Local self-copy destination pointer (skipped if `selfSize == 0` or `selfDst == nullptr`).
/// @param selfSrc Local self-copy source pointer.
/// @param selfSize Local self-copy size in bytes.
/// @param maxSpinCount Maximum polling iterations before timeout jailbreak.
template <HybridReceiveMode Mode = HybridReceiveMode::CoalescedWave>
MSCCLPP_DEVICE_INLINE void hybridAlltoAllWaveBlock(HybridPortChannelDeviceHandle* peerChans, int numPeers,
                                                   const uint64_t* sendDstOffsets, const uint64_t* sendSrcOffsets,
                                                   const uint64_t* sendSizes, const uint64_t* recvDstOffsets,
                                                   const uint64_t* recvSizes, uint8_t* selfDst, const uint8_t* selfSrc,
                                                   uint64_t selfSize, int64_t maxSpinCount = 100000000) {
  const uint32_t wSize = static_cast<uint32_t>(warpSize);
  const uint32_t numWarps = blockDim.x / wSize;
  MSCCLPP_ASSERT_DEVICE(numWarps > 0, "hybridAlltoAllWaveBlock requires blockDim.x >= warpSize");
  if (numWarps == 0) return;
  const uint32_t warpId = threadIdx.x / wSize;
  const uint32_t lane = threadIdx.x % wSize;

  // Phase 1: Post remote sends for all peers (LL16 small / M6 bulk).
  if (warpId < numWarps) {
    for (int p = static_cast<int>(warpId); p < numPeers; p += static_cast<int>(numWarps)) {
      peerChans[p].putWarp(sendDstOffsets[p], sendSrcOffsets[p], sendSizes[p], lane, wSize,
                           HybridPortChannelDeviceHandle::kFullWarpMask, maxSpinCount);
    }
  }

  // Phase 2: Overlap local self-rank copy while remote RDMA transfers are in flight.
  if (selfSize > 0 && selfDst != nullptr && selfSrc != nullptr) {
    hybridCopyLocalBlock(selfDst, selfSrc, selfSize);
  }

  // Phase 3: Receive from all remote peers with optional wave-coalesced M6 DUMP.
  bool anyNeedsFlush = false;
  if (warpId < numWarps) {
    for (int p = static_cast<int>(warpId); p < numPeers; p += static_cast<int>(numWarps)) {
      if constexpr (Mode == HybridReceiveMode::CoalescedWave) {
        anyNeedsFlush |= peerChans[p].recvWarpWithoutFlush(recvDstOffsets[p], recvSizes[p], lane, wSize,
                                                           HybridPortChannelDeviceHandle::kFullWarpMask, maxSpinCount);
      } else {
        peerChans[p].recvWarp(recvDstOffsets[p], recvSizes[p], lane, wSize,
                              HybridPortChannelDeviceHandle::kFullWarpMask, maxSpinCount);
      }
    }
  }

  if constexpr (Mode == HybridReceiveMode::CoalescedWave) {
    completeMultiQpReceiveVisibilityBlock(peerChans, numPeers, anyNeedsFlush, maxSpinCount);
  } else {
    __syncthreads();
  }
}

/// Uniform-size specialization of `hybridAlltoAllWaveBlock` where every peer transfers `perPeerBytes`
/// from `srcBase + peerRank * peerStride` to `dstBase + rank * peerStride`.
template <HybridReceiveMode Mode = HybridReceiveMode::CoalescedWave>
MSCCLPP_DEVICE_INLINE void hybridAlltoAllUniformWaveBlock(HybridPortChannelDeviceHandle* peerChans, int rank,
                                                          int worldSize, uint64_t srcBaseOffset, uint64_t dstBaseOffset,
                                                          uint64_t peerStride, uint64_t perPeerBytes,
                                                          int64_t maxSpinCount = 100000000) {
  const int numPeers = worldSize - 1;
  const uint32_t wSize = static_cast<uint32_t>(warpSize);
  const uint32_t numWarps = blockDim.x / wSize;
  MSCCLPP_ASSERT_DEVICE(numWarps > 0, "hybridAlltoAllUniformWaveBlock requires blockDim.x >= warpSize");
  if (numWarps == 0) return;
  const uint32_t warpId = threadIdx.x / wSize;
  const uint32_t lane = threadIdx.x % wSize;

  const uint64_t remoteDstOff = dstBaseOffset + static_cast<uint64_t>(rank) * peerStride;
  if (warpId < numWarps) {
    for (int p = static_cast<int>(warpId); p < numPeers; p += static_cast<int>(numWarps)) {
      const int peerRank = (p < rank) ? p : (p + 1);
      const uint64_t localSrcOff = srcBaseOffset + static_cast<uint64_t>(peerRank) * peerStride;
      peerChans[p].putWarp(remoteDstOff, localSrcOff, perPeerBytes, lane, wSize,
                           HybridPortChannelDeviceHandle::kFullWarpMask, maxSpinCount);
    }
  }

  if (perPeerBytes > 0) {
    uint8_t* selfDst = peerChans[0].localDstData_ + dstBaseOffset + static_cast<uint64_t>(rank) * peerStride;
    const uint8_t* selfSrc = peerChans[0].localSrcData_ + srcBaseOffset + static_cast<uint64_t>(rank) * peerStride;
    hybridCopyLocalBlock(selfDst, selfSrc, perPeerBytes);
  }

  bool anyNeedsFlush = false;
  if (warpId < numWarps) {
    for (int p = static_cast<int>(warpId); p < numPeers; p += static_cast<int>(numWarps)) {
      const int peerRank = (p < rank) ? p : (p + 1);
      const uint64_t localDstOff = dstBaseOffset + static_cast<uint64_t>(peerRank) * peerStride;
      if constexpr (Mode == HybridReceiveMode::CoalescedWave) {
        anyNeedsFlush |= peerChans[p].recvWarpWithoutFlush(localDstOff, perPeerBytes, lane, wSize,
                                                           HybridPortChannelDeviceHandle::kFullWarpMask, maxSpinCount);
      } else {
        peerChans[p].recvWarp(localDstOff, perPeerBytes, lane, wSize, HybridPortChannelDeviceHandle::kFullWarpMask,
                              maxSpinCount);
      }
    }
  }

  if constexpr (Mode == HybridReceiveMode::CoalescedWave) {
    completeMultiQpReceiveVisibilityBlock(peerChans, numPeers, anyNeedsFlush, maxSpinCount);
  } else {
    __syncthreads();
  }
}
#endif  // defined(MSCCLPP_DEVICE_COMPILE)

}  // namespace mscclpp

#endif  // MSCCLPP_HYBRID_PORT_CHANNEL_DEVICE_HPP_
