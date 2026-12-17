// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_MRC_EXCHANGE_HPP_
#define MSCCLPP_EP_MRC_EXCHANGE_HPP_

#include <cstddef>
#include <cstdint>
#include <mscclpp/device.hpp>

namespace mscclpp::ep {

inline constexpr size_t MrcChunkBytes = 256 * 1024;
inline constexpr int MrcMaxWindowDepth = 8;
inline constexpr size_t MrcDirectMaxWqeBytes = 4 * 1024 * 1024;
inline constexpr size_t MrcDirectSliceAlignment = 128;
inline constexpr size_t MrcDirectTinyFrameBytes = 64 * 1024;

MSCCLPP_HOST_DEVICE_INLINE constexpr size_t mrcCombineWireElementBytes(bool useBf16) {
  return useBf16 ? sizeof(uint16_t) : sizeof(float);
}

MSCCLPP_HOST_DEVICE_INLINE constexpr size_t mrcCombineWireTokenBytes(int hidden, bool useBf16) {
  return static_cast<size_t>(hidden) * mrcCombineWireElementBytes(useBf16);
}

struct MrcSlice {
  size_t offset;
  size_t bytes;
};

struct MrcTokenSlice {
  int offset;
  int count;
};

// Use a single QP (QP 0) for tiny payloads (<= tinyThreshold) to eliminate
// redundant multi-QP doorbells and CQ polls when one WQE suffices.
MSCCLPP_HOST_DEVICE_INLINE constexpr int effectiveMrcDirectQps(size_t totalBytes, int numChannels,
                                                               size_t tinyThreshold = MrcDirectTinyFrameBytes) {
  if (numChannels <= 1) return 1;
  return totalBytes <= tinyThreshold ? 1 : numChannels;
}

// Adaptive QP selection for self-describing frames (e.g. EPC-D):
// - minBytesPerQp == 0 disables adaptation and uses all numChannels QPs.
// - Otherwise uses clamp(ceil(totalBytes / minBytesPerQp), 1, numChannels),
//   so small payloads (including 0-byte frames) use 1 QP, medium payloads use 2-3 QPs,
//   and large payloads saturate all numChannels QPs.
MSCCLPP_HOST_DEVICE_INLINE constexpr int adaptiveMrcDirectQps(size_t totalBytes, int numChannels,
                                                              size_t minBytesPerQp = MrcDirectTinyFrameBytes) {
  if (numChannels <= 1) return 1;
  if (minBytesPerQp == 0) return numChannels;
  if (totalBytes <= minBytesPerQp) return 1;
  const size_t needed = (totalBytes - 1) / minBytesPerQp + 1;
  return needed >= static_cast<size_t>(numChannels) ? numChannels : static_cast<int>(needed);
}

// Partition totalTokens evenly across numChannels QPs so every token belongs
// exclusively to a single QP (never straddling two QPs). Enables lock-free
// per-QP signal publication and pipelined streaming without cross-QP barriers.
MSCCLPP_HOST_DEVICE_INLINE constexpr MrcTokenSlice computeMrcTokenSlice(int totalTokens, int q, int numChannels) {
  if (numChannels <= 1) return {0, (q == 0 && totalTokens > 0) ? totalTokens : 0};
  if (totalTokens <= 0 || q < 0 || q >= numChannels) return {totalTokens > 0 ? totalTokens : 0, 0};
  const int base = totalTokens / numChannels;
  const int extra = totalTokens % numChannels;
  const int count = base + (q < extra ? 1 : 0);
  const int offset = q * base + (q < extra ? q : extra);
  return {offset, count};
}

// Exact inverse of computeMrcTokenSlice for 0 <= tokenIdx < totalTokens.
MSCCLPP_HOST_DEVICE_INLINE constexpr int mrcTokenQp(int tokenIdx, int totalTokens, int numChannels) {
  if (numChannels <= 1 || totalTokens <= 0 || tokenIdx <= 0) return 0;
  const int base = totalTokens / numChannels;
  const int extra = totalTokens % numChannels;
  const int split = extra * (base + 1);
  if (tokenIdx < split) return tokenIdx / (base + 1);
  return extra + (tokenIdx - split) / base;
}

// Partition totalBytes evenly across numChannels QPs with cacheline/TMA-aligned
// start offsets when totalBytes >= numChannels * alignment. Tiny payloads stay on QP 0.
MSCCLPP_HOST_DEVICE_INLINE constexpr MrcSlice computeMrcSlice(size_t totalBytes, int q, int numChannels,
                                                              size_t alignment = MrcDirectSliceAlignment) {
  if (numChannels <= 1) return {0, q == 0 ? totalBytes : 0};
  if (totalBytes == 0 || q < 0 || q >= numChannels) return {totalBytes, 0};
  const size_t minStripeBytes = static_cast<size_t>(numChannels) * alignment;
  if (alignment == 0 || totalBytes < minStripeBytes) {
    return q == 0 ? MrcSlice{0, totalBytes} : MrcSlice{totalBytes, 0};
  }
  const size_t totalBlocks = totalBytes / alignment;
  const size_t baseBlocks = totalBlocks / static_cast<size_t>(numChannels);
  const size_t extraBlocks = totalBlocks % static_cast<size_t>(numChannels);
  const size_t lane = static_cast<size_t>(q);
  const size_t blocks = baseBlocks + (lane < extraBlocks ? 1 : 0);
  const size_t startBlock = lane * baseBlocks + (lane < extraBlocks ? lane : extraBlocks);
  const size_t offset = startBlock * alignment;
  const size_t tail = (q == numChannels - 1) ? (totalBytes % alignment) : 0;
  return {offset, blocks * alignment + tail};
}

// Post one QP lane's optional piggybacked header and byte slice as plain RDMA WRITEs
// (<= maxWqeBytes to stay on the BlueFlame path) terminated by exactly one
// RDMA_WRITE_WITH_IMM signal (or zero-byte signal when both are empty).
template <typename Adapter>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    void
    postMrcDirectSlice(Adapter& adapter, int q, size_t headerDestination, size_t headerSource, size_t headerBytes,
                       size_t destination, size_t source, MrcSlice slice, size_t maxWqeBytes = MrcDirectMaxWqeBytes) {
  const bool hasHeader = (q == 0 && headerBytes > 0);
  if (slice.bytes == 0) {
    if (hasHeader) {
      size_t offset = 0;
      while (offset < headerBytes) {
        const size_t remaining = headerBytes - offset;
        const size_t chunk = remaining <= maxWqeBytes ? remaining : maxWqeBytes;
        if (offset + chunk == headerBytes) {
          adapter.putWithSignal(q, headerDestination + offset, headerSource + offset, chunk);
        } else {
          adapter.put(q, headerDestination + offset, headerSource + offset, chunk);
        }
        offset += chunk;
      }
    } else {
      adapter.signal(q);
    }
  } else {
    if (hasHeader) {
      size_t offset = 0;
      while (offset < headerBytes) {
        const size_t remaining = headerBytes - offset;
        const size_t chunk = remaining <= maxWqeBytes ? remaining : maxWqeBytes;
        adapter.put(q, headerDestination + offset, headerSource + offset, chunk);
        offset += chunk;
      }
    }
    size_t offset = 0;
    while (offset < slice.bytes) {
      const size_t remaining = slice.bytes - offset;
      const size_t chunk = remaining <= maxWqeBytes ? remaining : maxWqeBytes;
      if (offset + chunk == slice.bytes) {
        adapter.putWithSignal(q, destination + slice.offset + offset, source + slice.offset + offset, chunk);
      } else {
        adapter.put(q, destination + slice.offset + offset, source + slice.offset + offset, chunk);
      }
      offset += chunk;
    }
  }
}

// One-shot direct signal-coalesced exchange for a single QP lane over an explicit byte slice.
// Piggybacks optional header on QP 0, posts plain RDMA WRITEs (<= MrcDirectMaxWqeBytes
// to stay on the BlueFlame path) and exactly one RDMA_WRITE_WITH_IMM signal per QP
// (zero application ACKs, zero redundant entry barriers), then waits and optionally flushes.
// Because every QP always emits and consumes exactly one signal, peers may send
// different payload byte counts (sparse batches or asymmetric compressed frames).
template <typename Adapter>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    void
    exchangeMrcDirectSlice(Adapter& adapter, int q, size_t headerDestination, size_t headerSource, size_t headerBytes,
                           size_t destination, size_t source, MrcSlice slice, size_t maxWqeBytes = MrcDirectMaxWqeBytes,
                           bool deferFlush = false) {
  postMrcDirectSlice(adapter, q, headerDestination, headerSource, headerBytes, destination, source, slice, maxWqeBytes);
  adapter.wait(q);
  if (!deferFlush) adapter.flush(q);
}

template <typename Adapter>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    void
    exchangeMrcDirectLane(Adapter& adapter, int q, size_t headerDestination, size_t headerSource, size_t headerBytes,
                          size_t destination, size_t source, size_t bytes, size_t maxWqeBytes = MrcDirectMaxWqeBytes,
                          bool deferFlush = false) {
  const MrcSlice slice = computeMrcSlice(bytes, q, adapter.width());
  exchangeMrcDirectSlice(adapter, q, headerDestination, headerSource, headerBytes, destination, source, slice,
                         maxWqeBytes, deferFlush);
}

// Asymmetric send/recv single-lane direct exchange when sender and receiver independently
// know sendQps (from local sendBytes) and recvQps (from expected recvBytes).
// Tiny payloads (<= MrcDirectTinyFrameBytes) use QP 0 only (0 doorbells/CQ polls on QPs 1..N-1).
template <typename Adapter, typename WaitReadyFn, typename OnCompleteFn>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    void
    exchangeMrcDirectStreamLaneAsym(Adapter& adapter, int q, int sendQps, int recvQps, size_t destination,
                                    size_t source, MrcSlice sendSlice, WaitReadyFn&& waitReadyFn,
                                    OnCompleteFn&& onCompleteFn, size_t maxWqeBytes = MrcDirectMaxWqeBytes,
                                    bool deferFlush = true) {
  if (q < sendQps) {
    if (sendSlice.bytes > 0) waitReadyFn();
    postMrcDirectSlice(adapter, q, 0, 0, 0, destination, source, sendSlice, maxWqeBytes);
  }
  if (q < recvQps) {
    adapter.wait(q);
    if (!deferFlush) adapter.flush(q);
    onCompleteFn(q);
  }
}

// Pipelined streaming exchange for a single Combine QP lane:
// waits for local worker CTAs to finish packing this QP's slice (via waitReadyFn when
// slice.bytes > 0), posts the RDMA WRITE_WITH_IMM (or zero-byte signal), waits for
// the remote peer's QP completion, and immediately invokes onCompleteFn(q) without
// waiting for any other QP.
template <typename Adapter, typename WaitReadyFn, typename OnCompleteFn>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    void
    exchangeMrcDirectStreamLane(Adapter& adapter, int q, size_t destination, size_t source, MrcSlice slice,
                                WaitReadyFn&& waitReadyFn, OnCompleteFn&& onCompleteFn,
                                size_t maxWqeBytes = MrcDirectMaxWqeBytes, bool deferFlush = true) {
  exchangeMrcDirectStreamLaneAsym(adapter, q, adapter.width(), adapter.width(), destination, source, slice,
                                  static_cast<WaitReadyFn&&>(waitReadyFn), static_cast<OnCompleteFn&&>(onCompleteFn),
                                  maxWqeBytes, deferFlush);
}

// Number of sub-waves per QP in pipelined streaming Combine raw exchange.
// Splitting each QP's token slice into 2 sub-waves lets all 4 QPs fire their
// first RDMA WRITE as soon as the first half of tokens is packed (1 wave of 64
// workers), saturating the NIC ~6-10 us earlier with zero receiver changes.
inline constexpr int MrcCombineStreamSubWaves = 2;

struct MrcStreamTokenTarget {
  int tokenIdx;
  int qp;
  int subWave;
};

MSCCLPP_HOST_DEVICE_INLINE MrcTokenSlice computeMrcSubWaveSlice(MrcTokenSlice qpSlice, int subWave,
                                                                int numSubWaves = MrcCombineStreamSubWaves) {
  if (qpSlice.count <= 0) return {qpSlice.offset, 0};
  if (numSubWaves <= 1) {
    return subWave == 0 ? qpSlice : MrcTokenSlice{qpSlice.offset + qpSlice.count, 0};
  }
  if (subWave < 0 || subWave >= numSubWaves) return {qpSlice.offset + qpSlice.count, 0};
  const int base = qpSlice.count / numSubWaves;
  const int rem = qpSlice.count % numSubWaves;
  const int count = base + (subWave < rem ? 1 : 0);
  const int relOffset = subWave * base + (subWave < rem ? subWave : rem);
  return {qpSlice.offset + relOffset, count};
}

// Raw streaming Combine sub-waves per QP (4 sub-waves => 8 tokens / 112 KiB per WQE at T=128 BF16).
inline constexpr int MrcCombineRawStreamSubWaves = 4;

// Exact inverse of computeMrcSubWaveSlice: returns the sub-wave index in [0, numSubWaves)
// owning tokenIdx within qpSlice.
MSCCLPP_HOST_DEVICE_INLINE int mrcTokenSubWave(int tokenIdx, MrcTokenSlice qpSlice, int numSubWaves) {
  const int waves = numSubWaves > 1 ? numSubWaves : 1;
  if (qpSlice.count <= 0 || tokenIdx <= qpSlice.offset) return 0;
  const int rel = tokenIdx - qpSlice.offset;
  if (rel >= qpSlice.count) return waves - 1;
  const int base = qpSlice.count / waves;
  const int rem = qpSlice.count % waves;
  const int remSpan = rem * (base + 1);
  if (rel < remSpan) return rel / (base + 1);
  return base > 0 ? rem + (rel - remSpan) / base : 0;
}

// Number of per-sub-wave signals transmitted on a QP for qpSlice (>= 1; 0-token sends 1 empty signal).
MSCCLPP_HOST_DEVICE_INLINE int mrcSubWaveSignalCount(MrcTokenSlice qpSlice, int numSubWaves) {
  const int waves = numSubWaves > 1 ? numSubWaves : 1;
  if (qpSlice.count <= 0) return 1;
  return qpSlice.count < waves ? qpSlice.count : waves;
}

// Bijection mapping linearIdx in [0, activeTokens) to (tokenIdx, qp, subWave)
// in sub-wave-major, QP-minor order so worker wave 0 packs sub-wave 0 across
// every active QP before wave 1 packs sub-wave 1.
MSCCLPP_HOST_DEVICE_INLINE MrcStreamTokenTarget
mrcCombineStreamTokenTarget(int linearIdx, int activeTokens, int numQps, int numSubWaves = MrcCombineStreamSubWaves) {
  if (activeTokens <= 0 || numQps <= 0 || linearIdx < 0 || linearIdx >= activeTokens) {
    return {-1, 0, 0};
  }
  const int waves = numSubWaves > 1 ? numSubWaves : 1;
  int rem = linearIdx;
  for (int s = 0; s < waves; ++s) {
    for (int q = 0; q < numQps; ++q) {
      const MrcTokenSlice qpSlice = computeMrcTokenSlice(activeTokens, q, numQps);
      const MrcTokenSlice sub = computeMrcSubWaveSlice(qpSlice, s, waves);
      if (rem < sub.count) {
        return {sub.offset + rem, q, s};
      }
      rem -= sub.count;
    }
  }
  return {-1, 0, 0};
}

// Configurable wave-pipelined Phase 1 helpers for SW=1 raw streaming Combine:
// - waveSplits in {0, 1}: unsliced 1-whole-token-per-CTA path with independent per-QP ready counters.
// - waveSplits == 2: 2-CTA-per-token slicing (Stage A packs QPs 0+1, Stage B packs QPs 2+3; each CTA
//   handles a disjoint 16-byte-aligned slice of Hidden with zero inter-CTA sync).
inline constexpr int MrcCombineWaveP1MaxSplits = 2;

MSCCLPP_HOST_DEVICE_INLINE constexpr int mrcCombineWaveP1VecAlign(size_t elemBytes) {
  const size_t vecBytes = 8 * elemBytes;
  return (vecBytes == 0 || vecBytes >= 16) ? 1 : static_cast<int>(16 / vecBytes);
}

MSCCLPP_HOST_DEVICE_INLINE constexpr int mrcCombineWaveP1AlignedBlocks(int hidden, size_t elemBytes) {
  if (hidden <= 0 || (hidden % 8) != 0) return 1;
  const int nHiddenVectors = hidden / 8;
  const int vecAlign = mrcCombineWaveP1VecAlign(elemBytes);
  if (vecAlign <= 0 || (nHiddenVectors % vecAlign) != 0) return 1;
  const int blocks = nHiddenVectors / vecAlign;
  return blocks > 0 ? blocks : 1;
}

inline constexpr int MrcCombineWaveP1MinTokens = 65;

MSCCLPP_HOST_DEVICE_INLINE constexpr bool useMrcCombineWaveP1(int waveSplits, int subWaves, int sendQps,
                                                              int activeTokens) {
  return waveSplits > 1 && subWaves == 1 && sendQps > 1 && activeTokens >= MrcCombineWaveP1MinTokens;
}

MSCCLPP_HOST_DEVICE_INLINE constexpr int mrcCombineWaveP1Splits(int qpTokenCount, int nWorkers, int totalAlignedBlocks,
                                                                int maxSplits = MrcCombineWaveP1MaxSplits) {
  if (qpTokenCount <= 0 || nWorkers <= 0 || totalAlignedBlocks <= 1 || maxSplits <= 1) return 1;
  int splits = nWorkers / qpTokenCount;
  if (splits < 1) splits = 1;
  if (splits > maxSplits) splits = maxSplits;
  if (splits > totalAlignedBlocks) splits = totalAlignedBlocks;
  return splits;
}

MSCCLPP_HOST_DEVICE_INLINE constexpr MrcTokenSlice computeMrcHiddenVecSlice(int nHiddenVectors, int vecAlign,
                                                                            int splitIdx, int numSplits) {
  if (numSplits <= 1) return splitIdx == 0 ? MrcTokenSlice{0, nHiddenVectors} : MrcTokenSlice{nHiddenVectors, 0};
  if (splitIdx < 0 || splitIdx >= numSplits) return {nHiddenVectors, 0};
  const int align = vecAlign > 0 ? vecAlign : 1;
  const int totalBlocks = nHiddenVectors / align;
  const int base = totalBlocks / numSplits;
  const int rem = totalBlocks % numSplits;
  const int blockCount = base + (splitIdx < rem ? 1 : 0);
  const int blockBegin = splitIdx * base + (splitIdx < rem ? splitIdx : rem);
  return {blockBegin * align, blockCount * align};
}

struct MrcWaveP1TaskTarget {
  int tokenIdx;
  int qp;
  int splitIdx;
  int numSplits;
};

MSCCLPP_HOST_DEVICE_INLINE constexpr int mrcCombineWaveP1TotalTasks(int activeTokens, int sendQps, int nWorkers,
                                                                    int totalAlignedBlocks,
                                                                    int maxSplits = MrcCombineWaveP1MaxSplits) {
  if (activeTokens <= 0 || sendQps <= 0) return 0;
  int total = 0;
  for (int q = 0; q < sendQps; ++q) {
    const MrcTokenSlice qpSlice = computeMrcTokenSlice(activeTokens, q, sendQps);
    if (qpSlice.count <= 0) continue;
    total += qpSlice.count * mrcCombineWaveP1Splits(qpSlice.count, nWorkers, totalAlignedBlocks, maxSplits);
  }
  return total;
}

// Exact bijection mapping linearTask in [0, totalTasks) to (tokenIdx, qp, splitIdx, numSplits)
// in QP-major order so all worker CTAs pack QP 0 first, then QP 1, QP 2, QP 3.
MSCCLPP_HOST_DEVICE_INLINE constexpr MrcWaveP1TaskTarget mrcCombineWaveP1TaskTarget(
    int linearTask, int activeTokens, int sendQps, int nWorkers, int totalAlignedBlocks,
    int maxSplits = MrcCombineWaveP1MaxSplits) {
  if (activeTokens <= 0 || sendQps <= 0 || linearTask < 0) return {-1, 0, 0, 1};
  int rem = linearTask;
  for (int q = 0; q < sendQps; ++q) {
    const MrcTokenSlice qpSlice = computeMrcTokenSlice(activeTokens, q, sendQps);
    if (qpSlice.count <= 0) continue;
    const int splits = mrcCombineWaveP1Splits(qpSlice.count, nWorkers, totalAlignedBlocks, maxSplits);
    const int qpTasks = qpSlice.count * splits;
    if (rem < qpTasks) {
      return {qpSlice.offset + rem / splits, q, rem % splits, splits};
    }
    rem -= qpTasks;
  }
  return {-1, 0, 0, 1};
}

// Sub-wave pipelined streaming Combine lane: posts sub-wave 0 via RDMA WRITE (no signal)
// as soon as sub-wave 0 tokens are packed, then posts sub-wave 1 via RDMA WRITE_WITH_IMM
// once sub-wave 1 is packed. Receiver still waits once per QP (RC in-order delivery).
template <typename Adapter, typename WaitSub0Fn, typename WaitSub1Fn, typename OnCompleteFn>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    void
    exchangeMrcDirectSubWaveStreamLaneAsym(Adapter& adapter, int q, int sendQps, int recvQps, size_t destination,
                                           size_t source, MrcTokenSlice tokenSlice, size_t tokenBytes,
                                           WaitSub0Fn&& waitSub0Fn, WaitSub1Fn&& waitSub1Fn,
                                           OnCompleteFn&& onCompleteFn, size_t maxWqeBytes = MrcDirectMaxWqeBytes,
                                           bool deferFlush = true) {
  if (q < sendQps) {
    const MrcTokenSlice sub0 = computeMrcSubWaveSlice(tokenSlice, 0, MrcCombineStreamSubWaves);
    const MrcTokenSlice sub1 = computeMrcSubWaveSlice(tokenSlice, 1, MrcCombineStreamSubWaves);
    if (sub0.count > 0 && sub1.count > 0) {
      waitSub0Fn();
      const size_t sub0Offset = static_cast<size_t>(sub0.offset) * tokenBytes;
      const size_t sub0Bytes = static_cast<size_t>(sub0.count) * tokenBytes;
      const size_t step = maxWqeBytes > 0 ? maxWqeBytes : MrcDirectMaxWqeBytes;
      for (size_t off = 0; off < sub0Bytes; off += step) {
        const size_t chunk = (sub0Bytes - off) < step ? (sub0Bytes - off) : step;
        adapter.put(q, destination + sub0Offset + off, source + sub0Offset + off, chunk);
      }
      waitSub1Fn();
      const MrcSlice slice1{static_cast<size_t>(sub1.offset) * tokenBytes,
                            static_cast<size_t>(sub1.count) * tokenBytes};
      postMrcDirectSlice(adapter, q, 0, 0, 0, destination, source, slice1, maxWqeBytes);
    } else if (sub0.count > 0) {
      waitSub0Fn();
      const MrcSlice slice0{static_cast<size_t>(sub0.offset) * tokenBytes,
                            static_cast<size_t>(sub0.count) * tokenBytes};
      postMrcDirectSlice(adapter, q, 0, 0, 0, destination, source, slice0, maxWqeBytes);
    } else {
      postMrcDirectSlice(adapter, q, 0, 0, 0, destination, source, MrcSlice{0, 0}, maxWqeBytes);
    }
  }
  if (q < recvQps) {
    adapter.wait(q);
    if (!deferFlush) adapter.flush(q);
    onCompleteFn(q);
  }
}

// Runtime-parameterized multi-sub-wave pipelined streaming Combine lane with per-sub-wave
// putWithSignal: every non-empty sub-wave posts RDMA WRITE_WITH_IMM as soon as its tokens are
// packed, and the receiver publishes onSubWaveCompleteFn(q, waveDone) (1..nRecvWaves) as each
// sub-wave arrives. Supports numSubWaves in {1, 2, 4}.
template <typename Adapter, typename WaitSubWaveFn, typename OnSubWavePostedFn, typename OnSubWaveCompleteFn>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    void
    exchangeMrcDirectMultiSubWaveStreamLaneAsymRuntime(
        Adapter& adapter, int q, int sendQps, int recvQps, int numSubWaves, size_t destination, size_t source,
        MrcTokenSlice sendSlice, MrcTokenSlice recvSlice, size_t tokenBytes, WaitSubWaveFn&& waitSubWaveFn,
        OnSubWavePostedFn&& onSubWavePostedFn, OnSubWaveCompleteFn&& onSubWaveCompleteFn,
        size_t maxWqeBytes = MrcDirectMaxWqeBytes, bool deferFlush = true) {
  const int waves = numSubWaves > 1 ? numSubWaves : 1;
  if (q < sendQps) {
    if (sendSlice.count <= 0) {
      postMrcDirectSlice(adapter, q, 0, 0, 0, destination, source, MrcSlice{0, 0}, maxWqeBytes);
      onSubWavePostedFn(q, 0);
    } else {
      for (int sw = 0; sw < waves; ++sw) {
        const MrcTokenSlice sub = computeMrcSubWaveSlice(sendSlice, sw, waves);
        if (sub.count <= 0) break;
        waitSubWaveFn(sw, sub.count);
        const MrcSlice slice{static_cast<size_t>(sub.offset) * tokenBytes, static_cast<size_t>(sub.count) * tokenBytes};
        postMrcDirectSlice(adapter, q, 0, 0, 0, destination, source, slice, maxWqeBytes);
        onSubWavePostedFn(q, sw);
      }
    }
  }
  if (q < recvQps) {
    const int nRecvWaves = mrcSubWaveSignalCount(recvSlice, waves);
    for (int w = 0; w < nRecvWaves; ++w) {
      adapter.wait(q);
      onSubWaveCompleteFn(q, w + 1);
    }
    if (!deferFlush) adapter.flush(q);
  }
}

template <int NumSubWaves, typename Adapter, typename WaitSubWaveFn, typename OnSubWaveCompleteFn>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    void
    exchangeMrcDirectMultiSubWaveStreamLaneAsym(Adapter& adapter, int q, int sendQps, int recvQps, size_t destination,
                                                size_t source, MrcTokenSlice sendSlice, MrcTokenSlice recvSlice,
                                                size_t tokenBytes, WaitSubWaveFn&& waitSubWaveFn,
                                                OnSubWaveCompleteFn&& onSubWaveCompleteFn,
                                                size_t maxWqeBytes = MrcDirectMaxWqeBytes, bool deferFlush = true) {
  static_assert(NumSubWaves >= 1);
  exchangeMrcDirectMultiSubWaveStreamLaneAsymRuntime(
      adapter, q, sendQps, recvQps, NumSubWaves, destination, source, sendSlice, recvSlice, tokenBytes,
      static_cast<WaitSubWaveFn&&>(waitSubWaveFn), [](int, int) {},
      static_cast<OnSubWaveCompleteFn&&>(onSubWaveCompleteFn), maxWqeBytes, deferFlush);
}

// Same as postMrcDirectSlice without header, but defers BlueFlame TMA source wait on the final
// putWithSignal. Returns true if the caller must invoke adapter.waitBlueFlameSource(true).
template <typename Adapter>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    bool
    postMrcDirectSliceDeferredBf(Adapter& adapter, int q, size_t destination, size_t source, MrcSlice slice,
                                 size_t maxWqeBytes = MrcDirectMaxWqeBytes) {
  if (slice.bytes == 0) {
    adapter.signal(q);
    return false;
  }
  size_t offset = 0;
  while (offset < slice.bytes) {
    const size_t chunk = (slice.bytes - offset > maxWqeBytes) ? maxWqeBytes : (slice.bytes - offset);
    const bool last = (offset + chunk == slice.bytes);
    if (last) {
      return adapter.putWithSignalDeferredBf(q, destination + slice.offset + offset, source + slice.offset + offset,
                                             chunk);
    }
    adapter.put(q, destination + slice.offset + offset, source + slice.offset + offset, chunk);
    offset += chunk;
  }
  return false;
}

// Same as postMrcDirectSliceDeferredBf, carrying 2-bit metadata in the terminating WRITE_WITH_IMM immediate.
template <typename Adapter>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    bool
    postMrcDirectSliceMetaDeferredBf(Adapter& adapter, int q, size_t destination, size_t source, MrcSlice slice,
                                     uint32_t meta, size_t maxWqeBytes = MrcDirectMaxWqeBytes) {
  if (slice.bytes == 0) {
    adapter.signalWithMeta(q, meta);
    return false;
  }
  size_t offset = 0;
  while (offset < slice.bytes) {
    const size_t chunk = (slice.bytes - offset > maxWqeBytes) ? maxWqeBytes : (slice.bytes - offset);
    const bool last = (offset + chunk == slice.bytes);
    if (last) {
      return adapter.putWithSignalMetaDeferredBf(q, destination + slice.offset + offset, source + slice.offset + offset,
                                                 chunk, meta);
    }
    adapter.put(q, destination + slice.offset + offset, source + slice.offset + offset, chunk);
    offset += chunk;
  }
  return false;
}

// Self-describing frame direct exchange (e.g. EPC-D / EPC-C-RLE) with adaptive QP selection.
// Sender uses adaptiveMrcDirectQps(sendBytes, width, minBytesPerQp): small payloads use 1 QP,
// medium payloads scale smoothly (2..width-1 QPs), and large payloads use all width QPs.
// Receiver always waits on QP 0 first (which carries the frame header at offset 0), reads the incoming
// frame size via readRecvBytesOnQp0(), broadcasts recvQps to lanes 0..width-1 via broadcastRecvQpsFn,
// and only lanes 1..recvQps-1 call adapter.wait(q). Handles arbitrary asymmetric and 0-byte peer frames.
template <typename Adapter, typename ReadRecvBytesFn, typename BroadcastRecvQpsFn>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    int
    exchangeMrcDirectSelfDescribingLane(Adapter& adapter, int q, size_t destination, size_t source, size_t sendBytes,
                                        ReadRecvBytesFn&& readRecvBytesOnQp0, BroadcastRecvQpsFn&& broadcastRecvQpsFn,
                                        size_t maxWqeBytes = MrcDirectMaxWqeBytes, bool deferFlush = true,
                                        size_t minBytesPerQp = MrcDirectTinyFrameBytes) {
  const int numChannels = adapter.width();
  const int sendQps = adaptiveMrcDirectQps(sendBytes, numChannels, minBytesPerQp);
  if (q < sendQps) {
    const MrcSlice slice = computeMrcSlice(sendBytes, q, sendQps);
    postMrcDirectSlice(adapter, q, 0, 0, 0, destination, source, slice, maxWqeBytes);
  }
  int recvQps = 1;
  if (q == 0) {
    adapter.wait(0);
    if (!deferFlush) adapter.flush(0);
    const size_t recvBytes = readRecvBytesOnQp0();
    recvQps = adaptiveMrcDirectQps(recvBytes, numChannels, minBytesPerQp);
  }
  recvQps = broadcastRecvQpsFn(q, recvQps);
  if (q > 0 && q < recvQps) {
    adapter.wait(q);
    if (!deferFlush) adapter.flush(q);
  }
  return recvQps;
}

// begin() is an application-consumption barrier. Each window has bounded chunks
// per QP. finish(count) progresses all active QPs, waits for their receive
// completions and application ACKs, and drains local sends before the next window.
template <typename Adapter>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    void
    exchangeMrcBatches(Adapter& adapter, size_t destination, size_t source, size_t bytes, int depth = 1) {
  adapter.begin();
  size_t offset = 0;
  while (offset < bytes) {
    int count = 0;
    while (count < adapter.width() * depth && offset < bytes) {
      const size_t remaining = bytes - offset;
      const size_t chunk = remaining < MrcChunkBytes ? remaining : MrcChunkBytes;
      adapter.post(count % adapter.width(), destination + offset, source + offset, chunk);
      ++count;
      offset += chunk;
      if (depth > 1 && count % adapter.width() == 0) adapter.progress();
    }
    adapter.finish(count < adapter.width() ? count : adapter.width());
  }
}

}  // namespace mscclpp::ep

#endif  // MSCCLPP_EP_MRC_EXCHANGE_HPP_
