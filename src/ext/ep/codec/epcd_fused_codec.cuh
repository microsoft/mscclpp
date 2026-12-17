// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EP_CODEC_EPCD_FUSED_CODEC_CUH_
#define MSCCLPP_EP_CODEC_EPCD_FUSED_CODEC_CUH_

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_runtime.h>

#include <mscclpp/bulk_device.hpp>
#endif

namespace mscclpp {
namespace ep {
namespace codec {

#if defined(__CUDACC__)
#define EPCD_FUSED_HD_INLINE __host__ __device__ __forceinline__
#else
#define EPCD_FUSED_HD_INLINE inline
#endif

inline constexpr uint32_t EpcdMagic = 0x44435045u;  // "EPCD" little-endian
inline constexpr uint16_t EpcdFusedVersion = 2u;
inline constexpr uint32_t EpcdMaxRunLen = 65536u;
inline constexpr uint32_t EpcdAlignBytes = 16u;
inline constexpr uint32_t EpcdHeaderBytes = 64u;
inline constexpr uint32_t EpcdTokenFlagDense = 0x80000000u;
inline constexpr uint32_t EpcdTokenBytesMask = 0x7FFFFFFFu;
inline constexpr uint32_t EpcdMaxSupportedRanks = 128u;
inline constexpr uint32_t EpcdMaxSupportedTopk = 16u;

enum class EpcdMode : uint16_t {
  Empty = 0,
  Compressed = 1,
};

enum class EpcdStatus : uint32_t {
  Ok = 0,
  BadMagic = 1,
  BadVersion = 2,
  BadMode = 3,
  StaleEpoch = 4,
  BadEndpoints = 5,
  BadShape = 6,
  BadFrameBytes = 7,
  BadSectionLayout = 8,
  BufferTooSmall = 9,
  TruncatedFrame = 10,
  CorruptDirectory = 11,
  CorruptRuns = 12,
};

// 64-byte self-describing fused EPC-D wire header placed at offset 0 of dispatchSendBuffer_ / dispatchRecvBuffer_.
struct alignas(16) EpcdFusedHeader {
  uint32_t magic;
  uint16_t version;
  uint16_t mode;
  uint32_t frameBytes;
  uint32_t nRemoteTokens;
  uint32_t hidden;
  uint32_t topk;
  uint32_t numRanks;
  uint32_t dirCapacity;
  uint64_t epoch;
  uint32_t metaOffset;
  uint32_t dirOffset;
  uint32_t payloadOffset;
  uint32_t payloadBytes;
  uint32_t senderRank;
  uint32_t receiverRank;
};
static_assert(sizeof(EpcdFusedHeader) == EpcdHeaderBytes, "EpcdFusedHeader must be exactly 64 bytes");

// Per-token directory entry enabling lock-free single-pass atomic bump-allocation in D#0.
struct alignas(8) EpcdFusedDirEntry {
  uint32_t offset;  // 16B-aligned byte offset from payloadOffset
  uint32_t desc;    // bit 31: EpcdTokenFlagDense; bits 30..0: exact encoded byte length
};
static_assert(sizeof(EpcdFusedDirEntry) == 8u, "EpcdFusedDirEntry must be 8 bytes");

EPCD_FUSED_HD_INLINE constexpr uint32_t epcdAlignUp(uint32_t value, uint32_t align) {
  return (value + align - 1u) & ~(align - 1u);
}

EPCD_FUSED_HD_INLINE constexpr uint64_t epcdAlignUp64(uint64_t value, uint64_t align) {
  return (value + align - 1u) & ~(align - 1u);
}

EPCD_FUSED_HD_INLINE constexpr uint32_t epcdMetaBytesPerToken(uint32_t topk) { return topk * 12u; }

EPCD_FUSED_HD_INLINE constexpr uint32_t epcdTokenRawBytes(uint32_t hidden) { return hidden * 2u; }

EPCD_FUSED_HD_INLINE constexpr uint32_t epcdTokenMaxAllocBytes(uint32_t hidden) {
  return epcdAlignUp(epcdTokenRawBytes(hidden), EpcdAlignBytes);
}

EPCD_FUSED_HD_INLINE uint32_t epcdFusedMetaOffset(uint32_t numRanks) {
  return epcdAlignUp(EpcdHeaderBytes + numRanks * 4u, EpcdAlignBytes);
}

EPCD_FUSED_HD_INLINE uint32_t epcdFusedDirOffset(uint32_t dirCapacity, uint32_t topk, uint32_t numRanks) {
  const uint64_t off = epcdAlignUp64(static_cast<uint64_t>(epcdFusedMetaOffset(numRanks)) +
                                         static_cast<uint64_t>(dirCapacity) * epcdMetaBytesPerToken(topk),
                                     EpcdAlignBytes);
  return off > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(off);
}

EPCD_FUSED_HD_INLINE uint32_t epcdFusedPayloadOffset(uint32_t dirCapacity, uint32_t topk, uint32_t numRanks) {
  const uint64_t off = epcdAlignUp64(static_cast<uint64_t>(epcdFusedDirOffset(dirCapacity, topk, numRanks)) +
                                         static_cast<uint64_t>(dirCapacity) * sizeof(EpcdFusedDirEntry),
                                     EpcdAlignBytes);
  return off > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(off);
}

// Guaranteed upper bound on wire frame bytes for any input (all tokens dense fallback).
EPCD_FUSED_HD_INLINE uint32_t epcdFusedMaxFrameBytes(uint32_t maxRemoteTokens, uint32_t hidden, uint32_t topk,
                                                     uint32_t numRanks) {
  const uint64_t payOff = epcdFusedPayloadOffset(maxRemoteTokens, topk, numRanks);
  const uint64_t maxPay = static_cast<uint64_t>(maxRemoteTokens) * epcdTokenMaxAllocBytes(hidden);
  const uint64_t total = epcdAlignUp64(payOff + maxPay, EpcdAlignBytes);
  return total > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(total);
}

EPCD_FUSED_HD_INLINE uint32_t epcdLoadU32Safe(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__)
  if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
    return *reinterpret_cast<const uint32_t*>(ptr);
  }
  const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
  return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16u);
#else
  uint32_t v = 0u;
  std::memcpy(&v, ptr, sizeof(uint32_t));
  return v;
#endif
}

EPCD_FUSED_HD_INLINE void epcdStoreU32Safe(uint8_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__)
  if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
    *reinterpret_cast<uint32_t*>(ptr) = val;
    return;
  }
  uint16_t* p16 = reinterpret_cast<uint16_t*>(ptr);
  p16[0] = static_cast<uint16_t>(val & 0xFFFFu);
  p16[1] = static_cast<uint16_t>(val >> 16u);
#else
  std::memcpy(ptr, &val, sizeof(uint32_t));
#endif
}

EPCD_FUSED_HD_INLINE EpcdStatus validateEpcdFusedHeader(const EpcdFusedHeader& hdr, uint64_t expectedEpoch,
                                                        uint32_t expectedSender, uint32_t expectedReceiver,
                                                        uint32_t expectedHidden, uint32_t expectedTopk,
                                                        uint32_t expectedNumRanks, uint32_t maxRemoteTokens,
                                                        uint32_t maxFrameCapacity, uint32_t actualReceivedBytes = 0u) {
  if (hdr.magic != EpcdMagic) return EpcdStatus::BadMagic;
  if (hdr.version != EpcdFusedVersion) return EpcdStatus::BadVersion;
  if (hdr.mode != static_cast<uint16_t>(EpcdMode::Empty) && hdr.mode != static_cast<uint16_t>(EpcdMode::Compressed)) {
    return EpcdStatus::BadMode;
  }
  if (hdr.epoch != expectedEpoch || expectedEpoch == 0u) return EpcdStatus::StaleEpoch;
  if (hdr.senderRank != expectedSender || hdr.receiverRank != expectedReceiver) {
    return EpcdStatus::BadEndpoints;
  }
  if (hdr.hidden != expectedHidden || hdr.topk != expectedTopk || hdr.numRanks != expectedNumRanks ||
      hdr.hidden == 0u || hdr.topk == 0u || hdr.topk > EpcdMaxSupportedTopk || hdr.numRanks == 0u ||
      hdr.numRanks > EpcdMaxSupportedRanks || hdr.nRemoteTokens > maxRemoteTokens ||
      hdr.dirCapacity > maxRemoteTokens || hdr.nRemoteTokens > hdr.dirCapacity) {
    return EpcdStatus::BadShape;
  }

  const uint32_t maxAllowed = epcdFusedMaxFrameBytes(maxRemoteTokens, expectedHidden, expectedTopk, expectedNumRanks);
  if (hdr.frameBytes < EpcdHeaderBytes || hdr.frameBytes > maxFrameCapacity || hdr.frameBytes > maxAllowed ||
      (hdr.frameBytes & (EpcdAlignBytes - 1u)) != 0u) {
    return EpcdStatus::BadFrameBytes;
  }
  if (actualReceivedBytes != 0u && actualReceivedBytes != hdr.frameBytes) {
    return EpcdStatus::TruncatedFrame;
  }

  const uint32_t expectedMetaOff = epcdFusedMetaOffset(hdr.numRanks);
  if (hdr.metaOffset != expectedMetaOff) return EpcdStatus::BadSectionLayout;

  if (hdr.mode == static_cast<uint16_t>(EpcdMode::Empty)) {
    if (hdr.nRemoteTokens != 0u || hdr.dirCapacity != 0u || hdr.payloadBytes != 0u ||
        hdr.dirOffset != expectedMetaOff || hdr.payloadOffset != expectedMetaOff || hdr.frameBytes != expectedMetaOff) {
      return EpcdStatus::BadSectionLayout;
    }
    return EpcdStatus::Ok;
  }

  if (hdr.nRemoteTokens == 0u) return EpcdStatus::BadSectionLayout;
  const uint32_t expectedDirOff = epcdFusedDirOffset(hdr.dirCapacity, hdr.topk, hdr.numRanks);
  const uint32_t expectedPayOff = epcdFusedPayloadOffset(hdr.dirCapacity, hdr.topk, hdr.numRanks);
  if (hdr.dirOffset != expectedDirOff || hdr.payloadOffset != expectedPayOff) {
    return EpcdStatus::BadSectionLayout;
  }
  const uint64_t maxPayload = static_cast<uint64_t>(hdr.nRemoteTokens) * epcdTokenMaxAllocBytes(hdr.hidden);
  if ((hdr.payloadBytes & (EpcdAlignBytes - 1u)) != 0u || static_cast<uint64_t>(hdr.payloadBytes) > maxPayload) {
    return EpcdStatus::BadSectionLayout;
  }
  const uint64_t expectedFrameBytes =
      epcdAlignUp64(static_cast<uint64_t>(expectedPayOff) + hdr.payloadBytes, EpcdAlignBytes);
  if (expectedFrameBytes > 0xFFFFFFFFull || hdr.frameBytes != static_cast<uint32_t>(expectedFrameBytes)) {
    return EpcdStatus::BadSectionLayout;
  }
  return EpcdStatus::Ok;
}

// ============================================================================
// Host Reference Fused EPC-D Codec (C++17/C++20, ASan/UBSan parity testing)
// ============================================================================

struct EpcdFusedHostInput {
  const uint16_t* tokensBf16;     // [nRemoteTokens * hidden]
  const int32_t* expertIds;       // [nRemoteTokens * topk]
  const float* topkWeights;       // [nRemoteTokens * topk]
  const int32_t* dstSlots;        // [nRemoteTokens * topk]
  const int32_t* nTokensPerRank;  // [numRanks]
  uint32_t nRemoteTokens;
  uint32_t dirCapacity;  // >= nRemoteTokens (e.g. workload.numTokens_), or 0 to default to nRemoteTokens
  uint32_t hidden;
  uint32_t topk;
  uint32_t numRanks;
  uint64_t epoch;
  uint32_t senderRank;
  uint32_t receiverRank;
};

struct EpcdFusedHostOutput {
  uint16_t* tokensBf16;     // [nRemoteTokens * hidden]
  int32_t* expertIds;       // [nRemoteTokens * topk]
  float* topkWeights;       // [nRemoteTokens * topk]
  int32_t* dstSlots;        // [nRemoteTokens * topk]
  int32_t* nTokensPerRank;  // [numRanks]
  uint32_t nRemoteTokensOut;
  EpcdMode modeOut;
};

inline uint32_t epcdCountRunsHost(const uint16_t* tok, uint32_t hidden) {
  uint32_t runs = 0u;
  uint32_t i = 0u;
  while (i < hidden) {
    const uint16_t v = tok[i];
    uint32_t len = 1u;
    while (i + len < hidden && tok[i + len] == v && len < EpcdMaxRunLen) ++len;
    ++runs;
    i += len;
  }
  return runs;
}

// Optional tokenOrder[nRemoteTokens] simulates out-of-order GPU warp atomic bump-allocation.
inline EpcdStatus encodeEpcdFusedHost(const EpcdFusedHostInput& in, uint8_t* dst, uint32_t dstCap,
                                      uint32_t* outFrameBytes, const uint32_t* tokenOrder = nullptr) {
  if (!dst || !outFrameBytes || in.hidden == 0u || in.topk == 0u || in.topk > EpcdMaxSupportedTopk ||
      in.numRanks == 0u || in.numRanks > EpcdMaxSupportedRanks || in.epoch == 0u) {
    return EpcdStatus::BadShape;
  }
  const uint32_t effectiveDirCap =
      (in.nRemoteTokens == 0u) ? 0u : (in.dirCapacity >= in.nRemoteTokens ? in.dirCapacity : in.nRemoteTokens);
  const uint32_t maxFrame = epcdFusedMaxFrameBytes(effectiveDirCap, in.hidden, in.topk, in.numRanks);
  if (dstCap < maxFrame) return EpcdStatus::BufferTooSmall;

  const uint32_t metaOff = epcdFusedMetaOffset(in.numRanks);
  const uint32_t dirOff = epcdFusedDirOffset(effectiveDirCap, in.topk, in.numRanks);
  const uint32_t payOff = epcdFusedPayloadOffset(effectiveDirCap, in.topk, in.numRanks);
  const uint32_t metaPerTok = epcdMetaBytesPerToken(in.topk);
  const uint32_t tokenRawB = epcdTokenRawBytes(in.hidden);

  if (in.nRemoteTokens == 0u) {
    std::memset(dst, 0, metaOff);
    EpcdFusedHeader hdr{};
    hdr.magic = EpcdMagic;
    hdr.version = EpcdFusedVersion;
    hdr.mode = static_cast<uint16_t>(EpcdMode::Empty);
    hdr.frameBytes = metaOff;
    hdr.nRemoteTokens = 0u;
    hdr.hidden = in.hidden;
    hdr.topk = in.topk;
    hdr.numRanks = in.numRanks;
    hdr.dirCapacity = 0u;
    hdr.epoch = in.epoch;
    hdr.metaOffset = metaOff;
    hdr.dirOffset = metaOff;
    hdr.payloadOffset = metaOff;
    hdr.payloadBytes = 0u;
    hdr.senderRank = in.senderRank;
    hdr.receiverRank = in.receiverRank;
    std::memcpy(dst, &hdr, sizeof(EpcdFusedHeader));
    std::memcpy(dst + EpcdHeaderBytes, in.nTokensPerRank, static_cast<size_t>(in.numRanks) * 4u);
    *outFrameBytes = metaOff;
    return EpcdStatus::Ok;
  }

  std::memset(dst, 0, payOff);
  std::memcpy(dst + EpcdHeaderBytes, in.nTokensPerRank, static_cast<size_t>(in.numRanks) * 4u);

  const size_t kBytes = static_cast<size_t>(in.topk) * 4u;
  auto* dir = reinterpret_cast<EpcdFusedDirEntry*>(dst + dirOff);
  uint8_t* pay = dst + payOff;
  uint32_t cursor = 0u;

  for (uint32_t ord = 0u; ord < in.nRemoteTokens; ++ord) {
    const uint32_t t = tokenOrder ? tokenOrder[ord] : ord;
    if (t >= in.nRemoteTokens) return EpcdStatus::BadShape;
    uint8_t* m = dst + metaOff + static_cast<size_t>(t) * metaPerTok;
    std::memcpy(m, in.expertIds + static_cast<size_t>(t) * in.topk, kBytes);
    std::memcpy(m + kBytes, in.topkWeights + static_cast<size_t>(t) * in.topk, kBytes);
    std::memcpy(m + 2u * kBytes, in.dstSlots + static_cast<size_t>(t) * in.topk, kBytes);

    const uint16_t* tok = in.tokensBf16 + static_cast<size_t>(t) * in.hidden;
    const uint32_t runs = epcdCountRunsHost(tok, in.hidden);
    const uint32_t rleBytes = runs * 4u;
    if (rleBytes < tokenRawB) {
      const uint32_t allocBytes = epcdAlignUp(rleBytes, EpcdAlignBytes);
      dir[t] = {cursor, rleBytes};
      uint8_t* recOut = pay + cursor;
      uint32_t i = 0u;
      uint32_t r = 0u;
      while (i < in.hidden) {
        const uint16_t v = tok[i];
        uint32_t len = 1u;
        while (i + len < in.hidden && tok[i + len] == v && len < EpcdMaxRunLen) ++len;
        epcdStoreU32Safe(recOut + r * 4u, ((len - 1u) << 16u) | static_cast<uint32_t>(v));
        ++r;
        i += len;
      }
      if (allocBytes > rleBytes) {
        std::memset(recOut + rleBytes, 0, allocBytes - rleBytes);
      }
      cursor += allocBytes;
    } else {
      const uint32_t allocBytes = epcdAlignUp(tokenRawB, EpcdAlignBytes);
      dir[t] = {cursor, tokenRawB | EpcdTokenFlagDense};
      std::memcpy(pay + cursor, tok, tokenRawB);
      if (allocBytes > tokenRawB) {
        std::memset(pay + cursor + tokenRawB, 0, allocBytes - tokenRawB);
      }
      cursor += allocBytes;
    }
  }

  const uint32_t finalFrameBytes = epcdAlignUp(payOff + cursor, EpcdAlignBytes);
  EpcdFusedHeader hdr{};
  hdr.magic = EpcdMagic;
  hdr.version = EpcdFusedVersion;
  hdr.mode = static_cast<uint16_t>(EpcdMode::Compressed);
  hdr.frameBytes = finalFrameBytes;
  hdr.nRemoteTokens = in.nRemoteTokens;
  hdr.hidden = in.hidden;
  hdr.topk = in.topk;
  hdr.numRanks = in.numRanks;
  hdr.dirCapacity = effectiveDirCap;
  hdr.epoch = in.epoch;
  hdr.metaOffset = metaOff;
  hdr.dirOffset = dirOff;
  hdr.payloadOffset = payOff;
  hdr.payloadBytes = cursor;
  hdr.senderRank = in.senderRank;
  hdr.receiverRank = in.receiverRank;
  std::memcpy(dst, &hdr, sizeof(EpcdFusedHeader));

  *outFrameBytes = finalFrameBytes;
  return EpcdStatus::Ok;
}

inline EpcdStatus decodeEpcdFusedHost(const uint8_t* src, uint32_t actualReceivedBytes, uint64_t expectedEpoch,
                                      uint32_t expectedSender, uint32_t expectedReceiver, uint32_t expectedHidden,
                                      uint32_t expectedTopk, uint32_t expectedNumRanks, uint32_t maxRemoteTokens,
                                      EpcdFusedHostOutput* out) {
  if (!src || !out || actualReceivedBytes < EpcdHeaderBytes) {
    return EpcdStatus::TruncatedFrame;
  }
  EpcdFusedHeader hdr{};
  std::memcpy(&hdr, src, sizeof(EpcdFusedHeader));
  const uint32_t maxFrameCap = epcdFusedMaxFrameBytes(maxRemoteTokens, expectedHidden, expectedTopk, expectedNumRanks);
  const EpcdStatus st =
      validateEpcdFusedHeader(hdr, expectedEpoch, expectedSender, expectedReceiver, expectedHidden, expectedTopk,
                              expectedNumRanks, maxRemoteTokens, maxFrameCap, actualReceivedBytes);
  if (st != EpcdStatus::Ok) return st;

  out->nRemoteTokensOut = hdr.nRemoteTokens;
  out->modeOut = static_cast<EpcdMode>(hdr.mode);
  std::memcpy(out->nTokensPerRank, src + EpcdHeaderBytes, static_cast<size_t>(hdr.numRanks) * 4u);

  if (hdr.nRemoteTokens == 0u) return EpcdStatus::Ok;

  const uint32_t metaPerTok = epcdMetaBytesPerToken(hdr.topk);
  const size_t kBytes = static_cast<size_t>(hdr.topk) * 4u;
  const uint32_t tokenRawB = epcdTokenRawBytes(hdr.hidden);
  const auto* dir = reinterpret_cast<const EpcdFusedDirEntry*>(src + hdr.dirOffset);
  const uint8_t* pay = src + hdr.payloadOffset;

  for (uint32_t t = 0u; t < hdr.nRemoteTokens; ++t) {
    const uint8_t* m = src + hdr.metaOffset + static_cast<size_t>(t) * metaPerTok;
    std::memcpy(out->expertIds + static_cast<size_t>(t) * hdr.topk, m, kBytes);
    std::memcpy(out->topkWeights + static_cast<size_t>(t) * hdr.topk, m + kBytes, kBytes);
    std::memcpy(out->dstSlots + static_cast<size_t>(t) * hdr.topk, m + 2u * kBytes, kBytes);

    const EpcdFusedDirEntry entry = dir[t];
    const bool isDense = (entry.desc & EpcdTokenFlagDense) != 0u;
    const uint32_t lenBytes = entry.desc & EpcdTokenBytesMask;
    if ((entry.offset & (EpcdAlignBytes - 1u)) != 0u || entry.offset > hdr.payloadBytes ||
        lenBytes > hdr.payloadBytes - entry.offset) {
      return EpcdStatus::CorruptDirectory;
    }

    uint16_t* dstTok = out->tokensBf16 + static_cast<size_t>(t) * hdr.hidden;
    if (isDense) {
      if (lenBytes != tokenRawB) return EpcdStatus::CorruptDirectory;
      std::memcpy(dstTok, pay + entry.offset, tokenRawB);
    } else {
      if ((lenBytes & 3u) != 0u || lenBytes == 0u || lenBytes >= tokenRawB) return EpcdStatus::CorruptDirectory;
      const uint32_t nRuns = lenBytes >> 2u;
      const uint8_t* recBytes = pay + entry.offset;
      uint32_t pos = 0u;
      for (uint32_t r = 0u; r < nRuns; ++r) {
        const uint32_t code = epcdLoadU32Safe(recBytes + r * 4u);
        const uint32_t runLen = (code >> 16u) + 1u;
        const uint16_t val = static_cast<uint16_t>(code & 0xFFFFu);
        if (pos + runLen > hdr.hidden) return EpcdStatus::CorruptRuns;
        for (uint32_t j = 0u; j < runLen; ++j) dstTok[pos + j] = val;
        pos += runLen;
      }
      if (pos != hdr.hidden) return EpcdStatus::CorruptRuns;
    }
  }
  return EpcdStatus::Ok;
}

// Fast predicate for a valid 1-run (4B) RLE directory entry that can be decoded by worker warps
// while warp 0 concurrently preloads cold RDMA routing metadata and destination pointers.
EPCD_FUSED_HD_INLINE constexpr bool epcdIsSingleRunDirEntry(const EpcdFusedDirEntry& entry, uint32_t payloadBytes) {
  const bool isDense = (entry.desc & EpcdTokenFlagDense) != 0u;
  const uint32_t lenBytes = entry.desc & EpcdTokenBytesMask;
  const uint32_t tokOff = entry.offset;
  return !isDense && lenBytes == 4u && (tokOff & (EpcdAlignBytes - 1u)) == 0u && tokOff <= payloadBytes &&
         4u <= payloadBytes - tokOff;
}

// ============================================================================
// Fused In-Kernel Device Warp-Cooperative Codec (D#0 Encode + D#2 Decode)
// Zero extra kernel launches, zero extra SMEM, zero HBM scratch roundtrips.
// ============================================================================
#if defined(__CUDACC__)

namespace detail {

static __device__ __forceinline__ uint32_t epcdWarpInclusiveScan(uint32_t val, uint32_t lane) {
  for (int offset = 1; offset < 32; offset <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, val, offset);
    if (static_cast<int>(lane) >= offset) val += n;
  }
  return val;
}

static __device__ __forceinline__ void epcdFillBf16Warp(uint16_t* dstTok, uint32_t start, uint32_t end, uint16_t val,
                                                        uint32_t lane) {
  const uint32_t len = end - start;
  if (len < 32u || (reinterpret_cast<uintptr_t>(dstTok) & 15u) != 0u) {
    for (uint32_t p = start + lane; p < end; p += 32u) dstTok[p] = val;
    return;
  }
  const uint32_t vecStart = (start + 7u) & ~7u;
  const uint32_t vecEnd = end & ~7u;
  if (start + lane < vecStart) dstTok[start + lane] = val;
  if (vecEnd > vecStart) {
    const uint32_t v2 = (static_cast<uint32_t>(val) << 16u) | static_cast<uint32_t>(val);
    const uint4 v8{v2, v2, v2, v2};
    auto* dst4 = reinterpret_cast<uint4*>(dstTok + vecStart);
    const uint32_t nVec = (vecEnd - vecStart) >> 3u;
    for (uint32_t i = lane; i < nVec; i += 32u) dst4[i] = v8;
  }
  if (vecEnd + lane < end) dstTok[vecEnd + lane] = val;
}

static __device__ __forceinline__ void epcdFillBf16Block(uint16_t* dstTok, uint32_t start, uint32_t end, uint16_t val,
                                                         uint32_t tid, uint32_t nThreads) {
  const uint32_t len = end - start;
  if (len < 32u || (reinterpret_cast<uintptr_t>(dstTok) & 15u) != 0u) {
    for (uint32_t p = start + tid; p < end; p += nThreads) dstTok[p] = val;
    return;
  }
  const uint32_t vecStart = (start + 7u) & ~7u;
  const uint32_t vecEnd = end & ~7u;
  for (uint32_t p = start + tid; p < vecStart; p += nThreads) dstTok[p] = val;
  if (vecEnd > vecStart) {
    const uint32_t v2 = (static_cast<uint32_t>(val) << 16u) | static_cast<uint32_t>(val);
    const uint4 v8{v2, v2, v2, v2};
    auto* dst4 = reinterpret_cast<uint4*>(dstTok + vecStart);
    const uint32_t nVec = (vecEnd - vecStart) >> 3u;
#pragma unroll 4
    for (uint32_t i = tid; i < nVec; i += nThreads) dst4[i] = v8;
  }
  for (uint32_t p = vecEnd + tid; p < end; p += nThreads) dstTok[p] = val;
}

static __device__ __forceinline__ void epcdZeroRange(uint8_t* dst, uint32_t begin, uint32_t end, uint32_t tid,
                                                     uint32_t nThreads) {
  if (begin >= end) return;
  if (((begin & 3u) == 0u) && ((end & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u)) {
    auto* dst32 = reinterpret_cast<uint32_t*>(dst + begin);
    const uint32_t nWords = (end - begin) >> 2u;
    const uint32_t zero = 0u;
    for (uint32_t i = tid; i < nWords; i += nThreads) {
#if defined(MSCCLPP_DEVICE_CUDA)
      asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(dst32 + i), "r"(zero) : "memory");
#else
      dst32[i] = zero;
#endif
    }
    return;
  }
  for (uint32_t i = begin + tid; i < end; i += nThreads) dst[i] = 0u;
}

}  // namespace detail

// Fused D#0 warp encoder: reads ws.staged directly from SMEM, atomically bump-allocates
// its compacted payload slice in dispatchSendBuffer_, and writes metadata + directory + payload.
template <int Hidden>
static __device__ __forceinline__ void epcdFusedEncodeTokenWarp(const uint16_t* __restrict__ stagedTok,
                                                                uint8_t* __restrict__ frameBase,
                                                                uint32_t* __restrict__ payloadCursor,
                                                                uint32_t remoteTokenIdx, uint32_t dirCapacity,
                                                                uint32_t topk, uint32_t numRanks, int32_t expertIdx,
                                                                float weight, int32_t dstSlot, uint32_t lane) {
  static_assert(Hidden > 0 && Hidden <= static_cast<int>(EpcdMaxRunLen));
  constexpr uint32_t kHidden = static_cast<uint32_t>(Hidden);
  constexpr uint32_t kTokenRawBytes = kHidden * 2u;

  const uint32_t metaOff = epcdFusedMetaOffset(numRanks);
  const uint32_t dirOff = epcdFusedDirOffset(dirCapacity, topk, numRanks);
  const uint32_t payOff = epcdFusedPayloadOffset(dirCapacity, topk, numRanks);

  // Write per-token routing metadata directly into the wire frame.
  if (lane < topk) {
    uint8_t* m = frameBase + metaOff + static_cast<size_t>(remoteTokenIdx) * epcdMetaBytesPerToken(topk);
    auto* expPtr = reinterpret_cast<int32_t*>(m);
    auto* wgtPtr = reinterpret_cast<float*>(expPtr + topk);
    auto* slotPtr = reinterpret_cast<int32_t*>(wgtPtr + topk);
    expPtr[lane] = expertIdx;
    wgtPtr[lane] = weight;
    slotPtr[lane] = dstSlot;
  }

  // Pass 1 (in SMEM): count run starts per lane and record first run start in this lane's slice.
  constexpr uint32_t kChunk = (kHidden + 31u) >> 5u;
  const uint32_t start = lane * kChunk;
  const uint32_t end = (start + kChunk < kHidden) ? (start + kChunk) : kHidden;

  uint32_t localRuns = 0u;
  uint32_t firstRunStart = 0u;
  if (start < end) {
    uint16_t prev = (start == 0u) ? static_cast<uint16_t>(~stagedTok[0]) : stagedTok[start - 1u];
    for (uint32_t i = start; i < end; ++i) {
      const uint16_t cur = stagedTok[i];
      if (i == 0u || cur != prev) {
        if (localRuns == 0u) firstRunStart = i;
        ++localRuns;
      }
      prev = cur;
    }
  }

  const uint32_t scan = detail::epcdWarpInclusiveScan(localRuns, lane);
  const uint32_t totalRuns = __shfl_sync(0xFFFFFFFFu, scan, 31);
  const uint32_t baseRun = scan - localRuns;

  auto* dir = reinterpret_cast<EpcdFusedDirEntry*>(frameBase + dirOff);
  uint8_t* payBase = frameBase + payOff;

  // Fast path: single constant run across the entire token (4B RLE record -> 16B aligned).
  if (totalRuns == 1u && 4u < kTokenRawBytes) {
    if (lane == 0u) {
      const uint32_t tokOff = atomicAdd(payloadCursor, EpcdAlignBytes);
      dir[remoteTokenIdx] = {tokOff, 4u};
      uint8_t* dst = payBase + tokOff;
      const uint32_t rec = ((kHidden - 1u) << 16u) | static_cast<uint32_t>(stagedTok[0]);
      *reinterpret_cast<uint4*>(dst) = make_uint4(rec, 0u, 0u, 0u);
    }
    return;
  }

  // Dense fallback when RLE would not shrink the token.
  if (totalRuns * 4u >= kTokenRawBytes) {
    constexpr uint32_t kAllocBytes = epcdAlignUp(kTokenRawBytes, EpcdAlignBytes);
    uint32_t tokOff = 0u;
    if (lane == 0u) {
      tokOff = atomicAdd(payloadCursor, kAllocBytes);
      dir[remoteTokenIdx] = {tokOff, kTokenRawBytes | EpcdTokenFlagDense};
    }
    tokOff = __shfl_sync(0xFFFFFFFFu, tokOff, 0);
    uint8_t* dst = payBase + tokOff;
    constexpr uint32_t kNumVec = kTokenRawBytes >> 4u;
    auto* dst4 = reinterpret_cast<uint4*>(dst);
    const auto* src4 = reinterpret_cast<const uint4*>(stagedTok);
    for (uint32_t i = lane; i < kNumVec; i += 32u) dst4[i] = src4[i];
    if constexpr ((kTokenRawBytes & 15u) != 0u) {
      const uint32_t tailStart = kNumVec << 4u;
      const auto* srcBytes = reinterpret_cast<const uint8_t*>(stagedTok);
      for (uint32_t i = tailStart + lane; i < kTokenRawBytes; i += 32u) dst[i] = srcBytes[i];
      for (uint32_t i = kTokenRawBytes + lane; i < kAllocBytes; i += 32u) dst[i] = 0u;
    }
    return;
  }

  // General RLE path (2 <= totalRuns < kHidden/2): emit directly from SMEM with zero extra SMEM.
  const uint32_t rleBytes = totalRuns * 4u;
  const uint32_t allocBytes = epcdAlignUp(rleBytes, EpcdAlignBytes);
  uint32_t tokOff = 0u;
  if (lane == 0u) {
    tokOff = atomicAdd(payloadCursor, allocBytes);
    dir[remoteTokenIdx] = {tokOff, rleBytes};
  }
  tokOff = __shfl_sync(0xFFFFFFFFu, tokOff, 0);
  uint8_t* recOut = payBase + tokOff;

  const uint32_t hasStartMask = __ballot_sync(0xFFFFFFFFu, localRuns > 0u);
  const uint32_t higherMask = (lane < 31u) ? (hasStartMask & (~0u << (lane + 1u))) : 0u;
  const int nextLane = higherMask != 0u ? (__ffs(higherMask) - 1) : -1;
  const uint32_t nextFirstStart = __shfl_sync(0xFFFFFFFFu, firstRunStart, nextLane >= 0 ? nextLane : 0);
  const uint32_t lastRunEnd = (nextLane >= 0) ? nextFirstStart : kHidden;

  if (localRuns == 1u) {
    const uint32_t runLen = lastRunEnd - firstRunStart;
    const uint32_t rec = ((runLen - 1u) << 16u) | static_cast<uint32_t>(stagedTok[firstRunStart]);
    epcdStoreU32Safe(recOut + baseRun * 4u, rec);
  } else if (localRuns > 1u) {
    uint32_t runStart = firstRunStart;
    uint16_t runVal = stagedTok[firstRunStart];
    uint32_t outIdx = baseRun;
    for (uint32_t i = firstRunStart + 1u; i < end; ++i) {
      const uint16_t cur = stagedTok[i];
      if (cur != runVal) {
        const uint32_t rec = ((i - runStart - 1u) << 16u) | static_cast<uint32_t>(runVal);
        epcdStoreU32Safe(recOut + outIdx * 4u, rec);
        ++outIdx;
        runStart = i;
        runVal = cur;
      }
    }
    const uint32_t rec = ((lastRunEnd - runStart - 1u) << 16u) | static_cast<uint32_t>(runVal);
    epcdStoreU32Safe(recOut + outIdx * 4u, rec);
  }

  // Zero trailing alignment padding inside [rleBytes, allocBytes).
  if (rleBytes + lane < allocBytes) {
    recOut[rleBytes + lane] = 0u;
  }
}

// Fused D#0 last-CTA header finalizer (runs inside dispatchControlFromScratch).
// Returns outBytes on tid == 0 (0 on other threads). When deferCursorReset is true,
// the caller is responsible for resetting *payloadCursor = 0 after signalling D#1.
static __device__ __forceinline__ uint32_t epcdFusedFinalizeFrame(
    uint8_t* __restrict__ frameBase, uint32_t* __restrict__ payloadCursor, uint32_t* __restrict__ sendBytesOut,
    uint32_t nRemoteTokens, uint32_t workloadNumTokens, uint32_t hidden, uint32_t topk, uint32_t numRanks,
    uint64_t epoch, uint32_t senderRank, uint32_t receiverRank, uint32_t frameCap, uint32_t tid, uint32_t nThreads,
    bool deferCursorReset = false) {
  const uint32_t rankCountsEnd = EpcdHeaderBytes + numRanks * 4u;
  const uint32_t metaOff = epcdFusedMetaOffset(numRanks);
  detail::epcdZeroRange(frameBase, rankCountsEnd, metaOff, tid, nThreads);

  const uint32_t effectiveDirCap = (nRemoteTokens == 0u) ? 0u : workloadNumTokens;
  const uint32_t dirOff = epcdFusedDirOffset(effectiveDirCap, topk, numRanks);
  const uint32_t payOff = epcdFusedPayloadOffset(effectiveDirCap, topk, numRanks);
  if (nRemoteTokens > 0u) {
    detail::epcdZeroRange(frameBase, metaOff + effectiveDirCap * epcdMetaBytesPerToken(topk), dirOff, tid, nThreads);
    detail::epcdZeroRange(frameBase, dirOff + effectiveDirCap * static_cast<uint32_t>(sizeof(EpcdFusedDirEntry)),
                          payOff, tid, nThreads);
  }

  uint32_t outBytes = 0u;
  if (tid == 0u) {
    const uint32_t payloadBytes = (nRemoteTokens == 0u) ? 0u : *payloadCursor;
    if (!deferCursorReset) {
      *payloadCursor = 0u;
    }
    const uint32_t finalFrameBytes =
        (nRemoteTokens == 0u) ? metaOff : epcdAlignUp(payOff + payloadBytes, EpcdAlignBytes);

    EpcdFusedHeader hdr{};
    hdr.magic = EpcdMagic;
    hdr.version = EpcdFusedVersion;
    hdr.mode = static_cast<uint16_t>(nRemoteTokens == 0u ? EpcdMode::Empty : EpcdMode::Compressed);
    hdr.frameBytes = finalFrameBytes;
    hdr.nRemoteTokens = nRemoteTokens;
    hdr.hidden = hidden;
    hdr.topk = topk;
    hdr.numRanks = numRanks;
    hdr.dirCapacity = effectiveDirCap;
    hdr.epoch = epoch;
    hdr.metaOffset = metaOff;
    hdr.dirOffset = (nRemoteTokens == 0u) ? metaOff : dirOff;
    hdr.payloadOffset = (nRemoteTokens == 0u) ? metaOff : payOff;
    hdr.payloadBytes = payloadBytes;
    hdr.senderRank = senderRank;
    hdr.receiverRank = receiverRank;
    uint4 words[4];
    static_assert(sizeof(words) == sizeof(EpcdFusedHeader));
    __builtin_memcpy(words, &hdr, sizeof(hdr));
    auto* dst4 = reinterpret_cast<uint4*>(frameBase);
    outBytes = (finalFrameBytes <= frameCap) ? finalFrameBytes : frameCap;
#if defined(MSCCLPP_DEVICE_CUDA)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                   :
                   : "l"(dst4 + i), "r"(words[i].x), "r"(words[i].y), "r"(words[i].z), "r"(words[i].w)
                   : "memory");
    }
    asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(sendBytesOut), "r"(outBytes) : "memory");
#else
    for (int i = 0; i < 4; ++i) dst4[i] = words[i];
    *sendBytesOut = outBytes;
#endif
  }
  return outBytes;
}

#if MSCCLPP_BULK_AVAILABLE
// Fused D#2 warp decoder: decodes one token from dispatchRecvBuffer_ directly into ws.staged (SMEM)
// and issues bulkFence() so ws.staged is immediately ready for TMA bulkStore forwarding.
template <int Hidden>
static __device__ __forceinline__ bool epcdFusedDecodeTokenWarp(const uint8_t* __restrict__ frameBase,
                                                                const EpcdFusedDirEntry& entry, uint32_t payloadOffset,
                                                                uint32_t payloadBytes, uint16_t* __restrict__ dstStaged,
                                                                mscclpp::BulkBarrier& barrier, uint32_t& phase,
                                                                uint32_t lane) {
  constexpr uint32_t kHidden = static_cast<uint32_t>(Hidden);
  constexpr uint32_t kTokenRawBytes = kHidden * 2u;

  const uint32_t tokOff = entry.offset;
  const bool isDense = (entry.desc & EpcdTokenFlagDense) != 0u;
  const uint32_t lenBytes = entry.desc & EpcdTokenBytesMask;
  if ((tokOff & (EpcdAlignBytes - 1u)) != 0u || tokOff > payloadBytes || lenBytes > payloadBytes - tokOff) {
    return false;
  }

  const uint8_t* srcPtr = frameBase + payloadOffset + tokOff;
  if (isDense) {
    if (lenBytes != kTokenRawBytes) return false;
    if constexpr ((kTokenRawBytes & 15u) == 0u) {
      if (lane == 0u) {
        barrier.arriveAndExpect(kTokenRawBytes);
        mscclpp::bulkLoad(dstStaged, srcPtr, kTokenRawBytes, barrier);
        barrier.wait(phase);
      }
      __syncwarp();
    } else {
      constexpr uint32_t kNumVec = kTokenRawBytes >> 4u;
      auto* dst4 = reinterpret_cast<uint4*>(dstStaged);
      const auto* src4 = reinterpret_cast<const uint4*>(srcPtr);
      for (uint32_t i = lane; i < kNumVec; i += 32u) dst4[i] = src4[i];
      auto* dstBytes = reinterpret_cast<uint8_t*>(dstStaged);
      for (uint32_t i = (kNumVec << 4u) + lane; i < kTokenRawBytes; i += 32u) dstBytes[i] = srcPtr[i];
      __syncwarp();
    }
    mscclpp::bulkFence();
    return true;
  }

  if ((lenBytes & 3u) != 0u || lenBytes == 0u || lenBytes >= kTokenRawBytes) {
    return false;
  }

  const uint32_t nRuns = lenBytes >> 2u;
  if (nRuns == 1u) {
    const uint32_t rec = epcdLoadU32Safe(srcPtr);
    const uint32_t runLen = (rec >> 16u) + 1u;
    if (runLen != kHidden) return false;
    const uint16_t val = static_cast<uint16_t>(rec & 0xFFFFu);
    detail::epcdFillBf16Warp(dstStaged, 0u, kHidden, val, lane);
    mscclpp::bulkFence();
    __syncwarp();
    return true;
  }

  uint32_t batchBase = 0u;
  for (uint32_t b = 0u; b < nRuns; b += 32u) {
    const uint32_t r = b + lane;
    uint32_t runLen = 0u;
    uint16_t val = 0u;
    if (r < nRuns) {
      const uint32_t rec = epcdLoadU32Safe(srcPtr + r * 4u);
      runLen = (rec >> 16u) + 1u;
      val = static_cast<uint16_t>(rec & 0xFFFFu);
    }
    const uint32_t scan = detail::epcdWarpInclusiveScan(runLen, lane);
    const uint32_t startPos = batchBase + scan - runLen;
    const uint32_t endPos = batchBase + scan;
    batchBase = __shfl_sync(0xFFFFFFFFu, endPos, 31);
    if (batchBase > kHidden) return false;

    const bool isLong = (r < nRuns) && (runLen >= 32u);
    if (r < nRuns && !isLong) {
      for (uint32_t p = startPos; p < endPos; ++p) dstStaged[p] = val;
    }
    uint32_t longMask = __ballot_sync(0xFFFFFFFFu, isLong);
    while (longMask != 0u) {
      const int srcLane = __ffs(longMask) - 1;
      longMask &= longMask - 1u;
      const uint32_t lStart = __shfl_sync(0xFFFFFFFFu, startPos, srcLane);
      const uint32_t lEnd = __shfl_sync(0xFFFFFFFFu, endPos, srcLane);
      const uint16_t lVal = static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(val), srcLane));
      detail::epcdFillBf16Warp(dstStaged, lStart, lEnd, lVal, lane);
    }
  }
  if (batchBase != kHidden) return false;
  mscclpp::bulkFence();
  __syncwarp();
  return true;
}

// Block-cooperative (NThreads = 256) fused encoder for hierarchicalDispatchKernelStream:
// scans ws.staged in SMEM across NThreads (8x fewer elements per thread than 1-warp encode)
// with only 68B static SMEM and bit-exact wire parity with epcdFusedEncodeTokenWarp.
template <int Hidden, int NThreads>
static __device__ __forceinline__ void epcdFusedEncodeTokenBlock(const uint16_t* __restrict__ stagedTok,
                                                                 uint8_t* __restrict__ frameBase,
                                                                 uint32_t* __restrict__ payloadCursor,
                                                                 uint32_t remoteTokenIdx, uint32_t dirCapacity,
                                                                 uint32_t topk, uint32_t numRanks, int32_t expertIdx,
                                                                 float weight, int32_t dstSlot, uint32_t tid) {
  static_assert(Hidden > 0 && Hidden <= static_cast<int>(EpcdMaxRunLen));
  static_assert(NThreads >= 32 && (NThreads % 32) == 0 && (NThreads / 32) <= 32);
  constexpr uint32_t kHidden = static_cast<uint32_t>(Hidden);
  constexpr uint32_t kTokenRawBytes = kHidden * 2u;
  constexpr uint32_t kNThreads = static_cast<uint32_t>(NThreads);
  constexpr uint32_t kNWarps = kNThreads >> 5u;

  const uint32_t warpId = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t metaOff = epcdFusedMetaOffset(numRanks);
  const uint32_t dirOff = epcdFusedDirOffset(dirCapacity, topk, numRanks);
  const uint32_t payOff = epcdFusedPayloadOffset(dirCapacity, topk, numRanks);

  // Write per-token routing metadata directly into the wire frame (Warp 0 carries route).
  // Use L1-bypassing cache-global stores on CUDA because dispatchSendBuffer_ is only read by NIC DMA.
  if (tid < topk) {
    uint8_t* m = frameBase + metaOff + static_cast<size_t>(remoteTokenIdx) * epcdMetaBytesPerToken(topk);
    auto* expPtr = reinterpret_cast<int32_t*>(m);
    auto* wgtPtr = reinterpret_cast<float*>(expPtr + topk);
    auto* slotPtr = reinterpret_cast<int32_t*>(wgtPtr + topk);
#if defined(MSCCLPP_DEVICE_CUDA)
    asm volatile("st.global.cg.s32 [%0], %1;" : : "l"(expPtr + tid), "r"(expertIdx) : "memory");
    asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(wgtPtr + tid), "f"(weight) : "memory");
    asm volatile("st.global.cg.s32 [%0], %1;" : : "l"(slotPtr + tid), "r"(dstSlot) : "memory");
#else
    expPtr[tid] = expertIdx;
    wgtPtr[tid] = weight;
    slotPtr[tid] = dstSlot;
#endif
  }

  // Pass 1 (in SMEM): count run starts per thread across all NThreads (4x u16 vectorized when aligned).
  constexpr uint32_t kChunk = (kHidden + kNThreads - 1u) / kNThreads;
  const uint32_t start = tid * kChunk;
  const uint32_t end = (start + kChunk < kHidden) ? (start + kChunk) : kHidden;

  uint32_t localRuns = 0u;
  uint32_t firstRunStart = 0u;
  if (start < end) {
    uint16_t prev = (start == 0u) ? static_cast<uint16_t>(~stagedTok[0]) : stagedTok[start - 1u];
    uint32_t i = start;
    if (((start & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(stagedTok) & 7u) == 0u)) {
      const uint32_t vecEnd = end & ~3u;
      for (; i < vecEnd; i += 4u) {
        const uint64_t w = *reinterpret_cast<const uint64_t*>(stagedTok + i);
        const uint64_t rep = static_cast<uint64_t>(prev) * 0x0001000100010001ULL;
        if (w != rep || i == 0u) {
          const uint16_t v0 = static_cast<uint16_t>(w);
          const uint16_t v1 = static_cast<uint16_t>(w >> 16u);
          const uint16_t v2 = static_cast<uint16_t>(w >> 32u);
          const uint16_t v3 = static_cast<uint16_t>(w >> 48u);
          if (i == 0u || v0 != prev) {
            if (localRuns == 0u) firstRunStart = i;
            ++localRuns;
          }
          if (v1 != v0) {
            if (localRuns == 0u) firstRunStart = i + 1u;
            ++localRuns;
          }
          if (v2 != v1) {
            if (localRuns == 0u) firstRunStart = i + 2u;
            ++localRuns;
          }
          if (v3 != v2) {
            if (localRuns == 0u) firstRunStart = i + 3u;
            ++localRuns;
          }
          prev = v3;
        }
      }
    }
    for (; i < end; ++i) {
      const uint16_t cur = stagedTok[i];
      if (i == 0u || cur != prev) {
        if (localRuns == 0u) firstRunStart = i;
        ++localRuns;
      }
      prev = cur;
    }
  }

  const uint32_t warpScan = detail::epcdWarpInclusiveScan(localRuns, lane);
  const uint32_t hasStartMask = __ballot_sync(0xFFFFFFFFu, localRuns > 0u);
  const int firstActiveLane = hasStartMask != 0u ? (__ffs(hasStartMask) - 1) : -1;
  const uint32_t warpFirstStart =
      (firstActiveLane >= 0) ? __shfl_sync(0xFFFFFFFFu, firstRunStart, firstActiveLane) : kHidden;

  __shared__ uint32_t sWarpTotals[kNWarps];
  __shared__ uint32_t sWarpFirstStart[kNWarps];
  __shared__ uint32_t sTokOff;
  if (lane == 31u) sWarpTotals[warpId] = warpScan;
  if (lane == 0u) sWarpFirstStart[warpId] = warpFirstStart;
  __syncthreads();

  uint32_t warpBase = 0u;
  uint32_t totalRuns = 0u;
  uint32_t nextWarpFirstStart = kHidden;
#pragma unroll
  for (uint32_t w = 0u; w < kNWarps; ++w) {
    const uint32_t wt = sWarpTotals[w];
    if (w < warpId) warpBase += wt;
    totalRuns += wt;
    if (w > warpId && nextWarpFirstStart == kHidden) {
      const uint32_t wf = sWarpFirstStart[w];
      if (wf < kHidden) nextWarpFirstStart = wf;
    }
  }

  auto* dir = reinterpret_cast<EpcdFusedDirEntry*>(frameBase + dirOff);
  uint8_t* payBase = frameBase + payOff;

  // Fast path: single constant run across the entire token (4B RLE record -> 16B aligned).
  // All tid < topk metadata writes were already ordered before tid == 0 by the Pass-1 __syncthreads(),
  // so no trailing __syncthreads() is required before tid == 0 publishes CTA completion.
  if (totalRuns == 1u && 4u < kTokenRawBytes) {
    if (tid == 0u) {
      const uint32_t tokOff = atomicAdd(payloadCursor, EpcdAlignBytes);
      uint8_t* dst = payBase + tokOff;
      const uint32_t rec = ((kHidden - 1u) << 16u) | static_cast<uint32_t>(stagedTok[0]);
#if defined(MSCCLPP_DEVICE_CUDA)
      const uint32_t zero = 0u;
      const uint32_t len4 = 4u;
      asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};"
                   :
                   : "l"(dir + remoteTokenIdx), "r"(tokOff), "r"(len4)
                   : "memory");
      asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %2, %2};" : : "l"(dst), "r"(rec), "r"(zero) : "memory");
#else
      dir[remoteTokenIdx] = {tokOff, 4u};
      *reinterpret_cast<uint4*>(dst) = make_uint4(rec, 0u, 0u, 0u);
#endif
    }
    return;
  }

  // Dense fallback when RLE would not shrink the token.
  if (totalRuns * 4u >= kTokenRawBytes) {
    constexpr uint32_t kAllocBytes = epcdAlignUp(kTokenRawBytes, EpcdAlignBytes);
    if (tid == 0u) {
      const uint32_t tokOff = atomicAdd(payloadCursor, kAllocBytes);
      dir[remoteTokenIdx] = {tokOff, kTokenRawBytes | EpcdTokenFlagDense};
      sTokOff = tokOff;
    }
    __syncthreads();
    uint8_t* dst = payBase + sTokOff;
    constexpr uint32_t kNumVec = kTokenRawBytes >> 4u;
    auto* dst4 = reinterpret_cast<uint4*>(dst);
    const auto* src4 = reinterpret_cast<const uint4*>(stagedTok);
    for (uint32_t i = tid; i < kNumVec; i += kNThreads) dst4[i] = src4[i];
    if constexpr ((kTokenRawBytes & 15u) != 0u) {
      const uint32_t tailStart = kNumVec << 4u;
      const auto* srcBytes = reinterpret_cast<const uint8_t*>(stagedTok);
      for (uint32_t i = tailStart + tid; i < kTokenRawBytes; i += kNThreads) dst[i] = srcBytes[i];
      for (uint32_t i = kTokenRawBytes + tid; i < kAllocBytes; i += kNThreads) dst[i] = 0u;
    }
    __syncthreads();
    return;
  }

  // General RLE path (2 <= totalRuns < kHidden/2).
  const uint32_t rleBytes = totalRuns * 4u;
  const uint32_t allocBytes = epcdAlignUp(rleBytes, EpcdAlignBytes);
  if (tid == 0u) {
    const uint32_t tokOff = atomicAdd(payloadCursor, allocBytes);
    dir[remoteTokenIdx] = {tokOff, rleBytes};
    sTokOff = tokOff;
  }
  __syncthreads();
  uint8_t* recOut = payBase + sTokOff;

  const uint32_t higherMask = (lane < 31u) ? (hasStartMask & (~0u << (lane + 1u))) : 0u;
  const int nextLane = higherMask != 0u ? (__ffs(higherMask) - 1) : -1;
  const uint32_t nextLaneStart = __shfl_sync(0xFFFFFFFFu, firstRunStart, nextLane >= 0 ? nextLane : 0);
  const uint32_t lastRunEnd = (nextLane >= 0) ? nextLaneStart : nextWarpFirstStart;
  const uint32_t baseRun = warpBase + warpScan - localRuns;

  if (localRuns == 1u) {
    const uint32_t runLen = lastRunEnd - firstRunStart;
    const uint32_t rec = ((runLen - 1u) << 16u) | static_cast<uint32_t>(stagedTok[firstRunStart]);
    epcdStoreU32Safe(recOut + baseRun * 4u, rec);
  } else if (localRuns > 1u) {
    uint32_t runStart = firstRunStart;
    uint16_t runVal = stagedTok[firstRunStart];
    uint32_t outIdx = baseRun;
    for (uint32_t i = firstRunStart + 1u; i < end; ++i) {
      const uint16_t cur = stagedTok[i];
      if (cur != runVal) {
        const uint32_t rec = ((i - runStart - 1u) << 16u) | static_cast<uint32_t>(runVal);
        epcdStoreU32Safe(recOut + outIdx * 4u, rec);
        ++outIdx;
        runStart = i;
        runVal = cur;
      }
    }
    const uint32_t rec = ((lastRunEnd - runStart - 1u) << 16u) | static_cast<uint32_t>(runVal);
    epcdStoreU32Safe(recOut + outIdx * 4u, rec);
  }

  if (rleBytes + tid < allocBytes) {
    recOut[rleBytes + tid] = 0u;
  }
  __syncthreads();
}

// Worker-subset decoder for a validated 1-run RLE entry (caller must synchronize + bulkFence()).
template <int Hidden, int NWorkerThreads>
static __device__ __forceinline__ bool epcdFusedDecodeSingleRun(const uint8_t* __restrict__ frameBase,
                                                                const EpcdFusedDirEntry& entry, uint32_t payloadOffset,
                                                                uint16_t* __restrict__ dstStaged, uint32_t workerTid) {
  constexpr uint32_t kHidden = static_cast<uint32_t>(Hidden);
  const uint32_t rec = epcdLoadU32Safe(frameBase + payloadOffset + entry.offset);
  const uint32_t runLen = (rec >> 16u) + 1u;
  if (runLen != kHidden) return false;
  const uint16_t val = static_cast<uint16_t>(rec & 0xFFFFu);
  detail::epcdFillBf16Block(dstStaged, 0u, kHidden, val, workerTid, static_cast<uint32_t>(NWorkerThreads));
  return true;
}

// Block-cooperative (NThreads = 256) fused decoder for hierarchicalDispatchKernelStream:
// decodes directly into ws.staged (SMEM) and synchronizes all NThreads + bulkFence() so
// ws.staged is immediately ready for TMA bulkStore forwarding.
template <int Hidden, int NThreads>
static __device__ __forceinline__ bool epcdFusedDecodeTokenBlock(const uint8_t* __restrict__ frameBase,
                                                                 const EpcdFusedDirEntry& entry, uint32_t payloadOffset,
                                                                 uint32_t payloadBytes,
                                                                 uint16_t* __restrict__ dstStaged,
                                                                 mscclpp::BulkBarrier& barrier, uint32_t& phase,
                                                                 uint32_t tid) {
  constexpr uint32_t kHidden = static_cast<uint32_t>(Hidden);
  constexpr uint32_t kTokenRawBytes = kHidden * 2u;
  constexpr uint32_t kNThreads = static_cast<uint32_t>(NThreads);

  const uint32_t tokOff = entry.offset;
  const bool isDense = (entry.desc & EpcdTokenFlagDense) != 0u;
  const uint32_t lenBytes = entry.desc & EpcdTokenBytesMask;
  if ((tokOff & (EpcdAlignBytes - 1u)) != 0u || tokOff > payloadBytes || lenBytes > payloadBytes - tokOff) {
    return false;
  }

  const uint8_t* srcPtr = frameBase + payloadOffset + tokOff;
  if (isDense) {
    if (lenBytes != kTokenRawBytes) return false;
    if constexpr ((kTokenRawBytes & 15u) == 0u) {
      if (tid == 0u) {
        barrier.arriveAndExpect(kTokenRawBytes);
        mscclpp::bulkLoad(dstStaged, srcPtr, kTokenRawBytes, barrier);
        barrier.wait(phase);
      }
    } else {
      constexpr uint32_t kNumVec = kTokenRawBytes >> 4u;
      auto* dst4 = reinterpret_cast<uint4*>(dstStaged);
      const auto* src4 = reinterpret_cast<const uint4*>(srcPtr);
      for (uint32_t i = tid; i < kNumVec; i += kNThreads) dst4[i] = src4[i];
      auto* dstBytes = reinterpret_cast<uint8_t*>(dstStaged);
      for (uint32_t i = (kNumVec << 4u) + tid; i < kTokenRawBytes; i += kNThreads) dstBytes[i] = srcPtr[i];
    }
    __syncthreads();
    mscclpp::bulkFence();
    return true;
  }

  if ((lenBytes & 3u) != 0u || lenBytes == 0u || lenBytes >= kTokenRawBytes) {
    return false;
  }

  const uint32_t nRuns = lenBytes >> 2u;
  if (nRuns == 1u) {
    const uint32_t rec = epcdLoadU32Safe(srcPtr);
    const uint32_t runLen = (rec >> 16u) + 1u;
    if (runLen != kHidden) return false;
    const uint16_t val = static_cast<uint16_t>(rec & 0xFFFFu);
    detail::epcdFillBf16Block(dstStaged, 0u, kHidden, val, tid, kNThreads);
    __syncthreads();
    mscclpp::bulkFence();
    return true;
  }

  __shared__ bool sDecodeOk;
  if (tid < 32u) {
    const bool ok =
        epcdFusedDecodeTokenWarp<Hidden>(frameBase, entry, payloadOffset, payloadBytes, dstStaged, barrier, phase, tid);
    if (tid == 0u) sDecodeOk = ok;
  }
  __syncthreads();
  return sDecodeOk;
}
#endif  // MSCCLPP_BULK_AVAILABLE

#endif  // defined(__CUDACC__)

}  // namespace codec
}  // namespace ep
}  // namespace mscclpp

#endif  // MSCCLPP_EP_CODEC_EPCD_FUSED_CODEC_CUH_
