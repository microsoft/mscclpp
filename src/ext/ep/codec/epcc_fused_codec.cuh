// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EP_CODEC_EPCC_FUSED_CODEC_CUH_
#define MSCCLPP_EP_CODEC_EPCC_FUSED_CODEC_CUH_

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace mscclpp {
namespace ep {
namespace codec {

#if defined(__CUDACC__)
#define EPCC_FUSED_HD_INLINE __host__ __device__ __forceinline__
#else
#define EPCC_FUSED_HD_INLINE inline
#endif

inline constexpr uint32_t EpccMagic = 0x43435045u;  // "EPCC" little-endian
inline constexpr uint16_t EpccFusedVersion = 2u;
inline constexpr uint16_t EpccFlagEmpty = 1u;
inline constexpr uint32_t EpccAlignBytes = 16u;
inline constexpr uint32_t EpccHeaderBytes = 64u;
inline constexpr uint32_t EpccEx16HeaderBytes = 16u;
inline constexpr uint16_t EpccEx16Escape = 0x7800u;
inline constexpr uint32_t EpccEx16ExpSpan = 15u;  // expCode 0..14; 15 is escape
inline constexpr uint32_t EpccEx16MinBaseExp = 1u;
inline constexpr uint32_t EpccEx16MaxBaseExp = 240u;  // baseExp + 14 <= 254 < 255 (Inf/NaN always escaped)
inline constexpr uint32_t EpccModeShift = 29u;
inline constexpr uint32_t EpccBytesMask = (1u << EpccModeShift) - 1u;
inline constexpr uint32_t EpccMaxHidden = 65536u;

enum class EpccTokenMode : uint8_t {
  Zero = 0,       // All hidden uint32_t words == 0 (0B payload)
  Const = 1,      // All hidden uint32_t words == offsetOrVal (0B payload)
  Rle = 2,        // nRuns * 8B of {uint32_t runLen, uint32_t bits}
  Bf16Exact = 3,  // All (bits & 0xFFFFu) == 0 -> hidden * 2B of uint16_t high halves
  Dense = 4,      // Raw hidden * 4B of uint32_t bits
  Ex16 = 5,       // 16B EpccEx16Header + hidden * 2B uint16_t codes + nExceptions * 4B uint32_t tail
};

enum class EpccStatus : uint32_t {
  Ok = 0,
  BadMagic = 1,
  BadVersion = 2,
  BadFlags = 3,
  StaleEpoch = 4,
  BadEndpoints = 5,
  BadShape = 6,
  BadFrameBytes = 7,
  BadSectionLayout = 8,
  BufferTooSmall = 9,
  TruncatedFrame = 10,
  CorruptDirectory = 11,
  CorruptRuns = 12,
  CorruptEx16 = 13,
};

// 64-byte self-describing fused EPC-C-EX16 wire header placed at offset 0 of each per-QP sub-frame.
struct alignas(16) EpccFusedHeader {
  uint32_t magic;
  uint16_t version;
  uint16_t flags;
  uint32_t frameBytes;
  uint32_t nTokens;
  uint32_t hidden;
  uint32_t dirOffset;
  uint32_t payloadOffset;
  uint32_t payloadBytes;
  uint64_t epoch;
  uint32_t senderRank;
  uint32_t receiverRank;
  uint32_t reserved[4];
};
static_assert(sizeof(EpccFusedHeader) == EpccHeaderBytes, "EpccFusedHeader must be exactly 64 bytes");

// Per-token directory entry enabling lock-free single-pass atomic bump-allocation in combineGatewayCodecToken.
struct alignas(8) EpccFusedDirEntry {
  uint32_t offsetOrVal;  // Mode::Const -> exact uint32_t bits; Mode::Zero -> 0; others -> 16B-aligned payload offset
  uint32_t desc;         // bits 31..29: EpccTokenMode; bits 28..0: exact payload byte length
};
static_assert(sizeof(EpccFusedDirEntry) == 8u, "EpccFusedDirEntry must be 8 bytes");

struct alignas(8) EpccRleRecord {
  uint32_t runLen;
  uint32_t bits;
};
static_assert(sizeof(EpccRleRecord) == 8u, "EpccRleRecord must be 8 bytes");

// 16-byte per-token header for MODE_EX16: keeps uint16_t codes[] and uint32_t exceptions[] 16B-aligned.
struct alignas(16) EpccEx16Header {
  uint32_t nExceptions;
  uint8_t baseExp;
  uint8_t reserved[11];
};
static_assert(sizeof(EpccEx16Header) == EpccEx16HeaderBytes, "EpccEx16Header must be 16 bytes");

EPCC_FUSED_HD_INLINE constexpr uint32_t epccAlignUp(uint32_t value, uint32_t align) {
  return (value + align - 1u) & ~(align - 1u);
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccMakeDirDesc(EpccTokenMode mode, uint32_t lenBytes) {
  return (static_cast<uint32_t>(mode) << EpccModeShift) | (lenBytes & EpccBytesMask);
}

EPCC_FUSED_HD_INLINE constexpr EpccTokenMode epccDirMode(uint32_t desc) {
  return static_cast<EpccTokenMode>(desc >> EpccModeShift);
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccDirBytes(uint32_t desc) { return desc & EpccBytesMask; }

EPCC_FUSED_HD_INLINE constexpr uint32_t epccTokenRawBytes(uint32_t hidden) { return hidden * 4u; }

EPCC_FUSED_HD_INLINE constexpr uint32_t epccTokenBf16Bytes(uint32_t hidden) { return hidden * 2u; }

EPCC_FUSED_HD_INLINE constexpr uint32_t epccTokenEx16Bytes(uint32_t hidden, uint32_t nExceptions) {
  return EpccEx16HeaderBytes + hidden * 2u + nExceptions * 4u;
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccTokenMaxAllocBytes(uint32_t hidden) {
  return epccAlignUp(epccTokenRawBytes(hidden), EpccAlignBytes);
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccFusedDirOffset() { return EpccHeaderBytes; }

EPCC_FUSED_HD_INLINE constexpr uint32_t epccFusedPayloadOffset(uint32_t nTokens) {
  return epccAlignUp(EpccHeaderBytes + nTokens * static_cast<uint32_t>(sizeof(EpccFusedDirEntry)), EpccAlignBytes);
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccFusedMaxFrameBytes(uint32_t maxTokens, uint32_t hidden) {
  return epccAlignUp(epccFusedPayloadOffset(maxTokens) + maxTokens * epccTokenMaxAllocBytes(hidden), EpccAlignBytes);
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccFusedMaxTokensPerQp(uint32_t maxTokens, uint32_t hidden, uint32_t nQps) {
  const uint32_t qps = (nQps > 0u) ? nQps : 1u;
  const uint32_t split = (maxTokens + qps - 1u) / qps;
  const uint32_t singleQpMax = (hidden > 0u) ? (65536u / (hidden * 4u)) : 0u;
  const uint32_t need = (singleQpMax > split) ? singleQpMax : split;
  return (need > maxTokens) ? maxTokens : need;
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccFusedQpSlotCapBytes(uint32_t maxTokens, uint32_t hidden, uint32_t nQps,
                                                                uint32_t slotAlign = 128u) {
  return epccAlignUp(epccFusedMaxFrameBytes(epccFusedMaxTokensPerQp(maxTokens, hidden, nQps), hidden), slotAlign);
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccFusedTotalBufferBytes(uint32_t maxTokens, uint32_t hidden, uint32_t nQps,
                                                                  uint32_t slotAlign = 128u) {
  const uint32_t qps = (nQps > 0u) ? nQps : 1u;
  return qps * epccFusedQpSlotCapBytes(maxTokens, hidden, qps, slotAlign);
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccFusedMaxTokensPerSubFrame(uint32_t maxTokens, uint32_t hidden,
                                                                      uint32_t nQps, uint32_t numSubWaves = 2u) {
  const uint32_t waves = (numSubWaves > 0u) ? numSubWaves : 1u;
  const uint32_t maxPerQp = epccFusedMaxTokensPerQp(maxTokens, hidden, nQps);
  return (maxPerQp + waves - 1u) / waves;
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccFusedSubFrameSlotCapBytes(uint32_t maxTokens, uint32_t hidden,
                                                                      uint32_t nQps, uint32_t numSubWaves = 2u,
                                                                      uint32_t slotAlign = 128u) {
  return epccAlignUp(
      epccFusedMaxFrameBytes(epccFusedMaxTokensPerSubFrame(maxTokens, hidden, nQps, numSubWaves), hidden), slotAlign);
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccFusedTotalSubFrameBufferBytes(uint32_t maxTokens, uint32_t hidden,
                                                                          uint32_t nQps, uint32_t numSubWaves = 2u,
                                                                          uint32_t slotAlign = 128u) {
  const uint32_t qps = (nQps > 0u) ? nQps : 1u;
  const uint32_t waves = (numSubWaves > 0u) ? numSubWaves : 1u;
  return qps * waves * epccFusedSubFrameSlotCapBytes(maxTokens, hidden, qps, waves, slotAlign);
}

EPCC_FUSED_HD_INLINE constexpr uint8_t epccChooseEx16BaseExp(uint32_t maxPackableExp) {
  if (maxPackableExp == 0u) return static_cast<uint8_t>(EpccEx16MinBaseExp);
  const uint32_t rawBase = (maxPackableExp >= (EpccEx16ExpSpan - 1u)) ? (maxPackableExp - (EpccEx16ExpSpan - 1u)) : 1u;
  if (rawBase < EpccEx16MinBaseExp) return static_cast<uint8_t>(EpccEx16MinBaseExp);
  if (rawBase > EpccEx16MaxBaseExp) return static_cast<uint8_t>(EpccEx16MaxBaseExp);
  return static_cast<uint8_t>(rawBase);
}

EPCC_FUSED_HD_INLINE constexpr bool epccEx16CanPack(uint32_t u, uint32_t baseExp) {
  if ((u & 0xFFFu) != 0u) return false;
  const uint32_t exp = (u >> 23u) & 0xFFu;
  return exp >= baseExp && exp < baseExp + EpccEx16ExpSpan;
}

EPCC_FUSED_HD_INLINE constexpr uint16_t epccEx16EncodeWord(uint32_t u, uint32_t baseExp) {
  const uint32_t sign = (u >> 31u) & 1u;
  const uint32_t expCode = ((u >> 23u) & 0xFFu) - baseExp;
  const uint32_t mant11 = (u >> 12u) & 0x7FFu;
  return static_cast<uint16_t>((sign << 15u) | (expCode << 11u) | mant11);
}

EPCC_FUSED_HD_INLINE constexpr bool epccEx16IsEscape(uint16_t code) {
  return (code & EpccEx16Escape) == EpccEx16Escape;
}

EPCC_FUSED_HD_INLINE constexpr uint32_t epccEx16DecodeWord(uint16_t code, uint32_t baseExp) {
  const uint32_t c = static_cast<uint32_t>(code);
  const uint32_t signBit = (c & 0x8000u) << 16u;
  const uint32_t expBits = (baseExp + ((c >> 11u) & 0xFu)) << 23u;
  const uint32_t mantBits = (c & 0x7FFu) << 12u;
  return signBit | expBits | mantBits;
}

EPCC_FUSED_HD_INLINE uint32_t epccLoadU32Safe(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(uint32_t));
  return v;
}

EPCC_FUSED_HD_INLINE void epccStoreU32Safe(uint8_t* p, uint32_t v) { std::memcpy(p, &v, sizeof(uint32_t)); }

EPCC_FUSED_HD_INLINE uint16_t epccLoadU16Safe(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, sizeof(uint16_t));
  return v;
}

EPCC_FUSED_HD_INLINE void epccStoreU16Safe(uint8_t* p, uint16_t v) { std::memcpy(p, &v, sizeof(uint16_t)); }

EPCC_FUSED_HD_INLINE EpccStatus validateEpccFusedHeader(const EpccFusedHeader& hdr, uint64_t expectedEpoch,
                                                        uint32_t expectedSender, uint32_t expectedReceiver,
                                                        uint32_t expectedHidden, uint32_t maxTokens, uint32_t frameCap,
                                                        uint32_t actualReceivedBytes = 0u) {
  if (hdr.magic != EpccMagic) return EpccStatus::BadMagic;
  if (hdr.version != EpccFusedVersion) return EpccStatus::BadVersion;
  if (hdr.flags != 0u && hdr.flags != EpccFlagEmpty) return EpccStatus::BadFlags;
  if (hdr.epoch != expectedEpoch) return EpccStatus::StaleEpoch;
  if (hdr.senderRank != expectedSender || hdr.receiverRank != expectedReceiver) {
    return EpccStatus::BadEndpoints;
  }
  if (hdr.hidden == 0u || hdr.hidden > EpccMaxHidden || hdr.hidden != expectedHidden || hdr.nTokens > maxTokens) {
    return EpccStatus::BadShape;
  }
  if (hdr.frameBytes < EpccHeaderBytes || hdr.frameBytes > frameCap || (hdr.frameBytes & (EpccAlignBytes - 1u)) != 0u) {
    return EpccStatus::BadFrameBytes;
  }
  if (actualReceivedBytes != 0u && hdr.frameBytes > actualReceivedBytes) {
    return EpccStatus::TruncatedFrame;
  }

  if (hdr.nTokens == 0u) {
    if (hdr.flags != EpccFlagEmpty || hdr.dirOffset != EpccHeaderBytes || hdr.payloadOffset != EpccHeaderBytes ||
        hdr.payloadBytes != 0u || hdr.frameBytes != EpccHeaderBytes) {
      return EpccStatus::BadSectionLayout;
    }
    return EpccStatus::Ok;
  }

  if (hdr.flags != 0u) return EpccStatus::BadFlags;
  const uint32_t expectedPayOff = epccFusedPayloadOffset(hdr.nTokens);
  if (hdr.dirOffset != EpccHeaderBytes || hdr.payloadOffset != expectedPayOff) {
    return EpccStatus::BadSectionLayout;
  }
  if ((hdr.payloadBytes & (EpccAlignBytes - 1u)) != 0u ||
      hdr.payloadBytes > hdr.nTokens * epccTokenMaxAllocBytes(hdr.hidden)) {
    return EpccStatus::BadSectionLayout;
  }
  if (hdr.frameBytes != epccAlignUp(hdr.payloadOffset + hdr.payloadBytes, EpccAlignBytes)) {
    return EpccStatus::BadFrameBytes;
  }
  return EpccStatus::Ok;
}

// ============================================================================
// Host Reference Encoder / Decoder (Bit-Exact uint32_t Preserving)
// ============================================================================
struct EpccFusedHostInput {
  const uint32_t* tokensBits;  // [nTokens * hidden] raw IEEE-754 FP32 bit patterns
  uint32_t nTokens;
  uint32_t hidden;
  uint64_t epoch;
  uint32_t senderRank;
  uint32_t receiverRank;
};

struct EpccFusedHostOutput {
  uint32_t* tokensBits;  // [nTokens * hidden]
  uint32_t nTokensOut;
  uint32_t modeCounts[6];  // diagnostic counts per EpccTokenMode (Zero, Const, Rle, Bf16Exact, Dense, Ex16)
};

// Optional tokenOrder[nTokens] simulates out-of-order GPU CTA atomic bump-allocation.
inline EpccStatus encodeEpccFusedHost(const EpccFusedHostInput& in, uint8_t* dst, uint32_t dstCap,
                                      uint32_t* outFrameBytes, const uint32_t* tokenOrder = nullptr) {
  if (!dst || !outFrameBytes) return EpccStatus::BufferTooSmall;
  if (in.hidden == 0u || in.hidden > EpccMaxHidden) return EpccStatus::BadShape;
  if (in.nTokens > 0u && !in.tokensBits) return EpccStatus::BadShape;

  if (in.nTokens == 0u) {
    if (dstCap < EpccHeaderBytes) return EpccStatus::BufferTooSmall;
    EpccFusedHeader hdr{};
    hdr.magic = EpccMagic;
    hdr.version = EpccFusedVersion;
    hdr.flags = EpccFlagEmpty;
    hdr.frameBytes = EpccHeaderBytes;
    hdr.nTokens = 0u;
    hdr.hidden = in.hidden;
    hdr.dirOffset = EpccHeaderBytes;
    hdr.payloadOffset = EpccHeaderBytes;
    hdr.payloadBytes = 0u;
    hdr.epoch = in.epoch;
    hdr.senderRank = in.senderRank;
    hdr.receiverRank = in.receiverRank;
    std::memcpy(dst, &hdr, sizeof(EpccFusedHeader));
    *outFrameBytes = EpccHeaderBytes;
    return EpccStatus::Ok;
  }

  const uint32_t maxNeed = epccFusedMaxFrameBytes(in.nTokens, in.hidden);
  if (dstCap < maxNeed) return EpccStatus::BufferTooSmall;

  const uint32_t dirOff = epccFusedDirOffset();
  const uint32_t payOff = epccFusedPayloadOffset(in.nTokens);
  const uint32_t dirEnd = dirOff + in.nTokens * static_cast<uint32_t>(sizeof(EpccFusedDirEntry));
  if (payOff > dirEnd) std::memset(dst + dirEnd, 0, payOff - dirEnd);

  auto* dir = reinterpret_cast<EpccFusedDirEntry*>(dst + dirOff);
  uint8_t* pay = dst + payOff;
  const uint32_t rawBytes = epccTokenRawBytes(in.hidden);
  const uint32_t bf16Bytes = epccTokenBf16Bytes(in.hidden);
  uint32_t cursor = 0u;

  for (uint32_t ord = 0u; ord < in.nTokens; ++ord) {
    const uint32_t t = tokenOrder ? tokenOrder[ord] : ord;
    if (t >= in.nTokens) return EpccStatus::BadShape;
    const uint32_t* tok = in.tokensBits + static_cast<size_t>(t) * in.hidden;

    const uint32_t refBits = tok[0];
    bool allZero = (refBits == 0u);
    bool allConst = true;
    bool allBf16 = ((refBits & 0xFFFFu) == 0u);
    uint32_t nRuns = 1u;
    uint32_t prev = refBits;
    uint32_t maxPackableExp = 0u;
    if ((refBits & 0xFFFu) == 0u) {
      const uint32_t e = (refBits >> 23u) & 0xFFu;
      if (e > 0u && e < 255u) maxPackableExp = e;
    }
    for (uint32_t i = 1u; i < in.hidden; ++i) {
      const uint32_t b = tok[i];
      if (b != 0u) allZero = false;
      if (b != refBits) allConst = false;
      if ((b & 0xFFFFu) != 0u) allBf16 = false;
      if (b != prev) {
        ++nRuns;
        prev = b;
      }
      if ((b & 0xFFFu) == 0u) {
        const uint32_t e = (b >> 23u) & 0xFFu;
        if (e > maxPackableExp && e < 255u) maxPackableExp = e;
      }
    }

    if (allZero) {
      dir[t] = {0u, epccMakeDirDesc(EpccTokenMode::Zero, 0u)};
      continue;
    }
    if (allConst) {
      dir[t] = {refBits, epccMakeDirDesc(EpccTokenMode::Const, 0u)};
      continue;
    }

    const uint8_t baseExp = epccChooseEx16BaseExp(maxPackableExp);
    uint32_t nExceptions = 0u;
    if (!allBf16) {
      for (uint32_t i = 0u; i < in.hidden; ++i) {
        if (!epccEx16CanPack(tok[i], baseExp)) ++nExceptions;
      }
    }

    const uint32_t rleBytes = nRuns * static_cast<uint32_t>(sizeof(EpccRleRecord));
    const uint32_t ex16Bytes = epccTokenEx16Bytes(in.hidden, nExceptions);
    const uint32_t bestNonRleBytes = allBf16 ? bf16Bytes : (ex16Bytes < rawBytes ? ex16Bytes : rawBytes);

    if (rleBytes < bestNonRleBytes) {
      const uint32_t allocBytes = epccAlignUp(rleBytes, EpccAlignBytes);
      dir[t] = {cursor, epccMakeDirDesc(EpccTokenMode::Rle, rleBytes)};
      uint8_t* recOut = pay + cursor;
      uint32_t runVal = tok[0];
      uint32_t runLen = 1u;
      uint32_t outIdx = 0u;
      for (uint32_t i = 1u; i < in.hidden; ++i) {
        if (tok[i] == runVal) {
          ++runLen;
        } else {
          epccStoreU32Safe(recOut + outIdx * 8u, runLen);
          epccStoreU32Safe(recOut + outIdx * 8u + 4u, runVal);
          ++outIdx;
          runVal = tok[i];
          runLen = 1u;
        }
      }
      epccStoreU32Safe(recOut + outIdx * 8u, runLen);
      epccStoreU32Safe(recOut + outIdx * 8u + 4u, runVal);
      if (allocBytes > rleBytes) std::memset(recOut + rleBytes, 0, allocBytes - rleBytes);
      cursor += allocBytes;
    } else if (allBf16) {
      const uint32_t allocBytes = epccAlignUp(bf16Bytes, EpccAlignBytes);
      dir[t] = {cursor, epccMakeDirDesc(EpccTokenMode::Bf16Exact, bf16Bytes)};
      uint8_t* outBuf = pay + cursor;
      for (uint32_t i = 0u; i < in.hidden; ++i) {
        epccStoreU16Safe(outBuf + i * 2u, static_cast<uint16_t>(tok[i] >> 16u));
      }
      if (allocBytes > bf16Bytes) std::memset(outBuf + bf16Bytes, 0, allocBytes - bf16Bytes);
      cursor += allocBytes;
    } else if (ex16Bytes < rawBytes) {
      const uint32_t allocBytes = epccAlignUp(ex16Bytes, EpccAlignBytes);
      dir[t] = {cursor, epccMakeDirDesc(EpccTokenMode::Ex16, ex16Bytes)};
      uint8_t* outBuf = pay + cursor;
      EpccEx16Header exHdr{};
      exHdr.nExceptions = nExceptions;
      exHdr.baseExp = baseExp;
      std::memcpy(outBuf, &exHdr, sizeof(exHdr));
      uint8_t* codesOut = outBuf + EpccEx16HeaderBytes;
      uint8_t* excOut = codesOut + bf16Bytes;
      uint32_t excIdx = 0u;
      for (uint32_t i = 0u; i < in.hidden; ++i) {
        if (epccEx16CanPack(tok[i], baseExp)) {
          epccStoreU16Safe(codesOut + i * 2u, epccEx16EncodeWord(tok[i], baseExp));
        } else {
          epccStoreU16Safe(codesOut + i * 2u, EpccEx16Escape);
          epccStoreU32Safe(excOut + excIdx * 4u, tok[i]);
          ++excIdx;
        }
      }
      if (allocBytes > ex16Bytes) std::memset(outBuf + ex16Bytes, 0, allocBytes - ex16Bytes);
      cursor += allocBytes;
    } else {
      const uint32_t allocBytes = epccAlignUp(rawBytes, EpccAlignBytes);
      dir[t] = {cursor, epccMakeDirDesc(EpccTokenMode::Dense, rawBytes)};
      std::memcpy(pay + cursor, tok, rawBytes);
      if (allocBytes > rawBytes) std::memset(pay + cursor + rawBytes, 0, allocBytes - rawBytes);
      cursor += allocBytes;
    }
  }

  const uint32_t finalFrameBytes = epccAlignUp(payOff + cursor, EpccAlignBytes);
  EpccFusedHeader hdr{};
  hdr.magic = EpccMagic;
  hdr.version = EpccFusedVersion;
  hdr.flags = 0u;
  hdr.frameBytes = finalFrameBytes;
  hdr.nTokens = in.nTokens;
  hdr.hidden = in.hidden;
  hdr.dirOffset = dirOff;
  hdr.payloadOffset = payOff;
  hdr.payloadBytes = cursor;
  hdr.epoch = in.epoch;
  hdr.senderRank = in.senderRank;
  hdr.receiverRank = in.receiverRank;
  std::memcpy(dst, &hdr, sizeof(EpccFusedHeader));
  *outFrameBytes = finalFrameBytes;
  return EpccStatus::Ok;
}

inline EpccStatus decodeEpccFusedHost(const uint8_t* src, uint32_t actualReceivedBytes, uint64_t expectedEpoch,
                                      uint32_t expectedSender, uint32_t expectedReceiver, uint32_t expectedHidden,
                                      uint32_t maxTokens, EpccFusedHostOutput* out) {
  if (!src || !out || actualReceivedBytes < EpccHeaderBytes) return EpccStatus::TruncatedFrame;
  EpccFusedHeader hdr{};
  std::memcpy(&hdr, src, sizeof(EpccFusedHeader));
  const uint32_t maxFrameCap = epccFusedMaxFrameBytes(maxTokens, expectedHidden);
  const EpccStatus st = validateEpccFusedHeader(hdr, expectedEpoch, expectedSender, expectedReceiver, expectedHidden,
                                                maxTokens, maxFrameCap, actualReceivedBytes);
  if (st != EpccStatus::Ok) return st;

  out->nTokensOut = hdr.nTokens;
  for (int m = 0; m < 6; ++m) out->modeCounts[m] = 0u;
  if (hdr.nTokens == 0u) return EpccStatus::Ok;

  const uint32_t rawBytes = epccTokenRawBytes(hdr.hidden);
  const uint32_t bf16Bytes = epccTokenBf16Bytes(hdr.hidden);
  const auto* dir = reinterpret_cast<const EpccFusedDirEntry*>(src + hdr.dirOffset);
  const uint8_t* pay = src + hdr.payloadOffset;

  for (uint32_t t = 0u; t < hdr.nTokens; ++t) {
    const EpccFusedDirEntry entry = dir[t];
    const EpccTokenMode mode = epccDirMode(entry.desc);
    const uint32_t lenBytes = epccDirBytes(entry.desc);
    uint32_t* dstTok = out->tokensBits + static_cast<size_t>(t) * hdr.hidden;

    switch (mode) {
      case EpccTokenMode::Zero: {
        if (lenBytes != 0u || entry.offsetOrVal != 0u) return EpccStatus::CorruptDirectory;
        std::memset(dstTok, 0, rawBytes);
        ++out->modeCounts[0];
        break;
      }
      case EpccTokenMode::Const: {
        if (lenBytes != 0u) return EpccStatus::CorruptDirectory;
        for (uint32_t i = 0u; i < hdr.hidden; ++i) dstTok[i] = entry.offsetOrVal;
        ++out->modeCounts[1];
        break;
      }
      case EpccTokenMode::Rle: {
        if ((entry.offsetOrVal & (EpccAlignBytes - 1u)) != 0u || entry.offsetOrVal > hdr.payloadBytes ||
            lenBytes > hdr.payloadBytes - entry.offsetOrVal || lenBytes == 0u || (lenBytes & 7u) != 0u ||
            lenBytes >= rawBytes) {
          return EpccStatus::CorruptDirectory;
        }
        const uint32_t nRuns = lenBytes >> 3u;
        const uint8_t* recBytes = pay + entry.offsetOrVal;
        uint32_t pos = 0u;
        for (uint32_t r = 0u; r < nRuns; ++r) {
          const uint32_t runLen = epccLoadU32Safe(recBytes + r * 8u);
          const uint32_t val = epccLoadU32Safe(recBytes + r * 8u + 4u);
          if (runLen == 0u || runLen > hdr.hidden - pos) return EpccStatus::CorruptRuns;
          for (uint32_t j = 0u; j < runLen; ++j) dstTok[pos + j] = val;
          pos += runLen;
        }
        if (pos != hdr.hidden) return EpccStatus::CorruptRuns;
        ++out->modeCounts[2];
        break;
      }
      case EpccTokenMode::Bf16Exact: {
        if ((entry.offsetOrVal & (EpccAlignBytes - 1u)) != 0u || entry.offsetOrVal > hdr.payloadBytes ||
            lenBytes != bf16Bytes || lenBytes > hdr.payloadBytes - entry.offsetOrVal) {
          return EpccStatus::CorruptDirectory;
        }
        const uint8_t* inBuf = pay + entry.offsetOrVal;
        for (uint32_t i = 0u; i < hdr.hidden; ++i) {
          dstTok[i] = static_cast<uint32_t>(epccLoadU16Safe(inBuf + i * 2u)) << 16u;
        }
        ++out->modeCounts[3];
        break;
      }
      case EpccTokenMode::Dense: {
        if ((entry.offsetOrVal & (EpccAlignBytes - 1u)) != 0u || entry.offsetOrVal > hdr.payloadBytes ||
            lenBytes != rawBytes || lenBytes > hdr.payloadBytes - entry.offsetOrVal) {
          return EpccStatus::CorruptDirectory;
        }
        std::memcpy(dstTok, pay + entry.offsetOrVal, rawBytes);
        ++out->modeCounts[4];
        break;
      }
      case EpccTokenMode::Ex16: {
        if ((entry.offsetOrVal & (EpccAlignBytes - 1u)) != 0u || entry.offsetOrVal > hdr.payloadBytes ||
            lenBytes < EpccEx16HeaderBytes + bf16Bytes || lenBytes >= rawBytes ||
            lenBytes > hdr.payloadBytes - entry.offsetOrVal) {
          return EpccStatus::CorruptDirectory;
        }
        const uint8_t* inBuf = pay + entry.offsetOrVal;
        EpccEx16Header exHdr{};
        std::memcpy(&exHdr, inBuf, sizeof(exHdr));
        if (exHdr.baseExp < EpccEx16MinBaseExp || exHdr.baseExp > EpccEx16MaxBaseExp ||
            exHdr.nExceptions > hdr.hidden || lenBytes != epccTokenEx16Bytes(hdr.hidden, exHdr.nExceptions)) {
          return EpccStatus::CorruptEx16;
        }
        const uint8_t* codesIn = inBuf + EpccEx16HeaderBytes;
        const uint8_t* excIn = codesIn + bf16Bytes;
        uint32_t excIdx = 0u;
        for (uint32_t i = 0u; i < hdr.hidden; ++i) {
          const uint16_t code = epccLoadU16Safe(codesIn + i * 2u);
          if (epccEx16IsEscape(code)) {
            if (excIdx >= exHdr.nExceptions) return EpccStatus::CorruptEx16;
            dstTok[i] = epccLoadU32Safe(excIn + excIdx * 4u);
            ++excIdx;
          } else {
            dstTok[i] = epccEx16DecodeWord(code, exHdr.baseExp);
          }
        }
        if (excIdx != exHdr.nExceptions) return EpccStatus::CorruptEx16;
        ++out->modeCounts[5];
        break;
      }
      default:
        return EpccStatus::CorruptDirectory;
    }
  }
  return EpccStatus::Ok;
}

// ============================================================================
// Fused In-Register Device CTA-Cooperative Codec (hierarchicalCombineKernelStream)
// Zero extra kernel launches, zero extra dynamic SMEM (reuses group.sharedTokens for RLE only).
// ============================================================================
#if defined(__CUDACC__)

namespace detail {

static __device__ __forceinline__ uint32_t epccWarpInclusiveScan(uint32_t val, uint32_t lane) {
  for (int offset = 1; offset < 32; offset <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, val, offset);
    if (static_cast<int>(lane) >= offset) val += n;
  }
  return val;
}

static __device__ __forceinline__ uint32_t epccWarpMax(uint32_t val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    if (other > val) val = other;
  }
  return val;
}

static __device__ __forceinline__ uint32_t epccWarpSum(uint32_t val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

static __device__ __forceinline__ void epccFillU32Warp(uint32_t* dstTok, uint32_t start, uint32_t end, uint32_t val,
                                                       uint32_t lane) {
  const uint32_t len = end - start;
  if (len < 16u || (reinterpret_cast<uintptr_t>(dstTok) & 15u) != 0u) {
    for (uint32_t p = start + lane; p < end; p += 32u) dstTok[p] = val;
    return;
  }
  const uint32_t vecStart = (start + 3u) & ~3u;
  const uint32_t vecEnd = end & ~3u;
  if (start + lane < vecStart) dstTok[start + lane] = val;
  if (vecEnd > vecStart) {
    const uint4 v4{val, val, val, val};
    auto* dst4 = reinterpret_cast<uint4*>(dstTok + vecStart);
    const uint32_t nVec = (vecEnd - vecStart) >> 2u;
    for (uint32_t i = lane; i < nVec; i += 32u) dst4[i] = v4;
  }
  if (vecEnd + lane < end) dstTok[vecEnd + lane] = val;
}

}  // namespace detail

// Fused in-register CTA encoder: consumes the 512-thread FP32 tokenSum[MaxVectorsPerThread]
// already held in registers by combineGatewayCodecToken, selects the smallest lossless mode
// among {Zero, Const, Rle, Bf16Exact, Ex16, Dense}, and atomically writes into QP sub-frame.
template <int Hidden, int NThreads, int MaxVectorsPerThread, typename VecT, typename SyncFn>
static __device__ __forceinline__ void epccFusedEncodeTokenCta(const VecT (&tokenSum)[MaxVectorsPerThread],
                                                               uint8_t* __restrict__ sharedScratch,
                                                               size_t sharedScratchBytes,
                                                               uint8_t* __restrict__ frameBase,
                                                               uint32_t* __restrict__ payloadCursor, uint32_t tokenIdx,
                                                               uint32_t nTokens, int tid, SyncFn&& syncFn) {
  static_assert(Hidden > 0 && Hidden % 8 == 0 && Hidden <= static_cast<int>(EpccMaxHidden));
  static_assert(NThreads > 0 && NThreads % 32 == 0 && NThreads <= 1024);
  constexpr uint32_t kHidden = static_cast<uint32_t>(Hidden);
  constexpr int kNHiddenVectors = Hidden / 8;
  constexpr int kNWarps = NThreads / 32;
  constexpr uint32_t kRawBytes = epccTokenRawBytes(kHidden);
  constexpr uint32_t kBf16Bytes = epccTokenBf16Bytes(kHidden);

  const int warpIdx = tid >> 5;
  const uint32_t lane = static_cast<uint32_t>(tid & 31);
  const uint32_t dirOff = epccFusedDirOffset();
  const uint32_t payOff = epccFusedPayloadOffset(nTokens);
  auto* dir = reinterpret_cast<EpccFusedDirEntry*>(frameBase + dirOff);
  uint8_t* payBase = frameBase + payOff;

  __shared__ uint32_t smemRefBits;
  __shared__ uint32_t smemWarpFlags[kNWarps];
  __shared__ uint32_t smemWarpMaxExp[kNWarps];
  __shared__ uint32_t smemWarpAdj[kNWarps];
  __shared__ uint32_t smemTokOff;

  if (tid == 0) {
    const auto* firstWords = reinterpret_cast<const uint32_t*>(&tokenSum[0]);
    smemRefBits = firstWords[0];
  }
  syncFn();
  const uint32_t refBits = smemRefBits;

  bool localZero = true;
  bool localConst = true;
  bool localBf16 = true;
  uint32_t localMaxExp = 0u;
  uint32_t localAdjChanges = 0u;
#pragma unroll
  for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
    const int vectorIdx = tid + stepIdx * NThreads;
    if (vectorIdx < kNHiddenVectors) {
      const auto* words = reinterpret_cast<const uint32_t*>(&tokenSum[stepIdx]);
      uint32_t prev = words[0];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t b = words[k];
        localZero = localZero && (b == 0u);
        localConst = localConst && (b == refBits);
        localBf16 = localBf16 && ((b & 0xFFFFu) == 0u);
        if (k > 0 && b != prev) ++localAdjChanges;
        prev = b;
        if ((b & 0xFFFu) == 0u) {
          const uint32_t e = (b >> 23u) & 0xFFu;
          if (e > localMaxExp && e < 255u) localMaxExp = e;
        }
      }
    }
  }

  const uint32_t wFlags = (__all_sync(0xFFFFFFFFu, localZero) ? 1u : 0u) |
                          (__all_sync(0xFFFFFFFFu, localConst) ? 2u : 0u) |
                          (__all_sync(0xFFFFFFFFu, localBf16) ? 4u : 0u);
  const uint32_t wMaxExp = detail::epccWarpMax(localMaxExp);
  const uint32_t wAdj = detail::epccWarpSum(localAdjChanges);
  if (lane == 0u) {
    smemWarpFlags[warpIdx] = wFlags;
    smemWarpMaxExp[warpIdx] = wMaxExp;
    smemWarpAdj[warpIdx] = wAdj;
  }
  syncFn();

  uint32_t ctaFlags = 7u;
  uint32_t ctaMaxExp = 0u;
  uint32_t ctaAdj = 0u;
#pragma unroll
  for (int w = 0; w < kNWarps; ++w) {
    ctaFlags &= smemWarpFlags[w];
    if (smemWarpMaxExp[w] > ctaMaxExp) ctaMaxExp = smemWarpMaxExp[w];
    ctaAdj += smemWarpAdj[w];
  }

  // Fast paths: 0-byte payload for all-zero and all-constant tokens.
  if ((ctaFlags & 1u) != 0u) {
    if (tid == 0) dir[tokenIdx] = {0u, epccMakeDirDesc(EpccTokenMode::Zero, 0u)};
    return;
  }
  if ((ctaFlags & 2u) != 0u) {
    if (tid == 0) dir[tokenIdx] = {refBits, epccMakeDirDesc(EpccTokenMode::Const, 0u)};
    return;
  }

  const bool allBf16 = (ctaFlags & 4u) != 0u;

  // Skip RLE SMEM scatter completely on high-entropy tokens (e.g., normal_() sums where ctaAdj >> 1792).
  if (sharedScratchBytes >= kRawBytes && (ctaAdj + 1u) * static_cast<uint32_t>(sizeof(EpccRleRecord)) < kBf16Bytes) {
    __shared__ uint32_t smemWarpRuns[kNWarps];
    __shared__ uint32_t smemWarpFirstStart[kNWarps];

    auto* smemVec = reinterpret_cast<VecT*>(sharedScratch);
#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int vectorIdx = tid + stepIdx * NThreads;
      if (vectorIdx < kNHiddenVectors) smemVec[vectorIdx] = tokenSum[stepIdx];
    }
    syncFn();

    const auto* smemU32 = reinterpret_cast<const uint32_t*>(sharedScratch);
    constexpr uint32_t kChunk = (kHidden + static_cast<uint32_t>(NThreads) - 1u) / static_cast<uint32_t>(NThreads);
    const uint32_t start = static_cast<uint32_t>(tid) * kChunk;
    const uint32_t end = (start + kChunk < kHidden) ? (start + kChunk) : kHidden;

    uint32_t localRuns = 0u;
    uint32_t firstRunStart = kHidden;
    if (start < end) {
      uint32_t prev = (start == 0u) ? ~smemU32[0] : smemU32[start - 1u];
      for (uint32_t i = start; i < end; ++i) {
        const uint32_t cur = smemU32[i];
        if (i == 0u || cur != prev) {
          if (localRuns == 0u) firstRunStart = i;
          ++localRuns;
        }
        prev = cur;
      }
    }

    const uint32_t warpScan = detail::epccWarpInclusiveScan(localRuns, lane);
    const uint32_t activeMask = __ballot_sync(0xFFFFFFFFu, localRuns > 0u);
    const int firstActive = activeMask != 0u ? (__ffs(activeMask) - 1) : -1;
    const uint32_t wf = __shfl_sync(0xFFFFFFFFu, firstRunStart, firstActive >= 0 ? firstActive : 0);
    if (lane == 31u) smemWarpRuns[warpIdx] = warpScan;
    if (lane == 0u) smemWarpFirstStart[warpIdx] = (firstActive >= 0) ? wf : kHidden;
    syncFn();

    if (warpIdx == 0) {
      const uint32_t wVal = (lane < static_cast<uint32_t>(kNWarps)) ? smemWarpRuns[lane] : 0u;
      const uint32_t ws = detail::epccWarpInclusiveScan(wVal, lane);
      if (lane < static_cast<uint32_t>(kNWarps)) smemWarpRuns[lane] = ws;
    }
    syncFn();

    const uint32_t totalRuns = smemWarpRuns[kNWarps - 1];
    const uint32_t rleBytes = totalRuns * static_cast<uint32_t>(sizeof(EpccRleRecord));

    if (rleBytes < kBf16Bytes) {
      const uint32_t allocBytes = epccAlignUp(rleBytes, EpccAlignBytes);
      if (tid == 0) {
        const uint32_t tokOff = atomicAdd(payloadCursor, allocBytes);
        dir[tokenIdx] = {tokOff, epccMakeDirDesc(EpccTokenMode::Rle, rleBytes)};
        smemTokOff = tokOff;
      }
      syncFn();
      uint8_t* recOut = payBase + smemTokOff;

      const uint32_t warpBase = (warpIdx == 0) ? 0u : smemWarpRuns[warpIdx - 1];
      const uint32_t baseRun = warpBase + warpScan - localRuns;

      const uint32_t higherMask = (lane < 31u) ? (activeMask & (~0u << (lane + 1u))) : 0u;
      const int nextLane = higherMask != 0u ? (__ffs(higherMask) - 1) : -1;
      const uint32_t nextLaneStart = __shfl_sync(0xFFFFFFFFu, firstRunStart, nextLane >= 0 ? nextLane : 0);
      uint32_t lastRunEnd = kHidden;
      if (nextLane >= 0) {
        lastRunEnd = nextLaneStart;
      } else {
        for (int w = warpIdx + 1; w < kNWarps; ++w) {
          if (smemWarpFirstStart[w] < kHidden) {
            lastRunEnd = smemWarpFirstStart[w];
            break;
          }
        }
      }

      if (localRuns == 1u) {
        epccStoreU32Safe(recOut + baseRun * 8u, lastRunEnd - firstRunStart);
        epccStoreU32Safe(recOut + baseRun * 8u + 4u, smemU32[firstRunStart]);
      } else if (localRuns > 1u) {
        uint32_t runStart = firstRunStart;
        uint32_t runVal = smemU32[firstRunStart];
        uint32_t outIdx = baseRun;
        for (uint32_t i = firstRunStart + 1u; i < end; ++i) {
          const uint32_t cur = smemU32[i];
          if (cur != runVal) {
            epccStoreU32Safe(recOut + outIdx * 8u, i - runStart);
            epccStoreU32Safe(recOut + outIdx * 8u + 4u, runVal);
            ++outIdx;
            runStart = i;
            runVal = cur;
          }
        }
        epccStoreU32Safe(recOut + outIdx * 8u, lastRunEnd - runStart);
        epccStoreU32Safe(recOut + outIdx * 8u + 4u, runVal);
      }
      if (rleBytes + static_cast<uint32_t>(tid) < allocBytes) {
        recOut[rleBytes + static_cast<uint32_t>(tid)] = 0u;
      }
      return;
    }
  }

  // Exact BF16 high-half packing (2.00x lossless when all low 16 bits are 0, e.g. normal_() m=1).
  if (allBf16) {
    constexpr uint32_t kAllocBytes = epccAlignUp(kBf16Bytes, EpccAlignBytes);
    if (tid == 0) {
      const uint32_t tokOff = atomicAdd(payloadCursor, kAllocBytes);
      dir[tokenIdx] = {tokOff, epccMakeDirDesc(EpccTokenMode::Bf16Exact, kBf16Bytes)};
      smemTokOff = tokOff;
    }
    syncFn();
    auto* dst4 = reinterpret_cast<uint4*>(payBase + smemTokOff);
#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int vectorIdx = tid + stepIdx * NThreads;
      if (vectorIdx < kNHiddenVectors) {
        const auto* w = reinterpret_cast<const uint32_t*>(&tokenSum[stepIdx]);
        const uint32_t p0 = (w[0] >> 16u) | (w[1] & 0xFFFF0000u);
        const uint32_t p1 = (w[2] >> 16u) | (w[3] & 0xFFFF0000u);
        const uint32_t p2 = (w[4] >> 16u) | (w[5] & 0xFFFF0000u);
        const uint32_t p3 = (w[6] >> 16u) | (w[7] & 0xFFFF0000u);
        dst4[vectorIdx] = make_uint4(p0, p1, p2, p3);
      }
    }
    return;
  }

  // MODE_EX16: 16-bit fast path (1 sign + 4 exp-delta + 11 mantissa) + raw uint32_t exception tail.
  // Zero SMEM scatter: stepIdx=0 (vecs 0..511) followed by stepIdx=1 (vecs 512..895) is already contiguous!
  // Recomputes 16-bit codes during the uint4 store pass (saving 16 regs/thread) and packs both
  // 2-step warp+CTA prefix sums into one uint32_t (halving CTA barriers from 4 -> 2).
  const uint8_t baseExp = epccChooseEx16BaseExp(ctaMaxExp);
  __shared__ uint32_t smemExcWarp[kNWarps];
  uint32_t excBase[MaxVectorsPerThread];
  uint32_t totalExceptions = 0u;
  uint8_t excMasks[MaxVectorsPerThread];

  if constexpr (MaxVectorsPerThread == 2) {
    uint32_t myExc[2] = {0u, 0u};
#pragma unroll
    for (int stepIdx = 0; stepIdx < 2; ++stepIdx) {
      const int vectorIdx = tid + stepIdx * NThreads;
      uint8_t myMask = 0u;
      if (vectorIdx < kNHiddenVectors) {
        const auto* w = reinterpret_cast<const uint32_t*>(&tokenSum[stepIdx]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          if (!epccEx16CanPack(w[k], baseExp)) {
            myMask |= static_cast<uint8_t>(1u << k);
            ++myExc[stepIdx];
          }
        }
      }
      excMasks[stepIdx] = myMask;
    }
    // Max sum per step across 512 threads = 4096 < 65536, so low/high 16-bit lanes never carry.
    const uint32_t packedExc = myExc[0] | (myExc[1] << 16u);
    const uint32_t wScan = detail::epccWarpInclusiveScan(packedExc, lane);
    if (lane == 31u) smemExcWarp[warpIdx] = wScan;
    syncFn();
    if (warpIdx == 0) {
      const uint32_t wVal = (lane < static_cast<uint32_t>(kNWarps)) ? smemExcWarp[lane] : 0u;
      const uint32_t ws = detail::epccWarpInclusiveScan(wVal, lane);
      if (lane < static_cast<uint32_t>(kNWarps)) smemExcWarp[lane] = ws;
    }
    syncFn();
    const uint32_t warpBasePacked = (warpIdx == 0) ? 0u : smemExcWarp[warpIdx - 1];
    const uint32_t totalsPacked = smemExcWarp[kNWarps - 1];
    const uint32_t total0 = totalsPacked & 0xFFFFu;
    const uint32_t total1 = totalsPacked >> 16u;
    excBase[0] = (warpBasePacked & 0xFFFFu) + (wScan & 0xFFFFu) - myExc[0];
    excBase[1] = total0 + (warpBasePacked >> 16u) + (wScan >> 16u) - myExc[1];
    totalExceptions = total0 + total1;
  } else {
#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int vectorIdx = tid + stepIdx * NThreads;
      uint32_t myExc = 0u;
      uint8_t myMask = 0u;
      if (vectorIdx < kNHiddenVectors) {
        const auto* w = reinterpret_cast<const uint32_t*>(&tokenSum[stepIdx]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          if (!epccEx16CanPack(w[k], baseExp)) {
            myMask |= static_cast<uint8_t>(1u << k);
            ++myExc;
          }
        }
      }
      excMasks[stepIdx] = myMask;
      const uint32_t wScan = detail::epccWarpInclusiveScan(myExc, lane);
      if (lane == 31u) smemExcWarp[warpIdx] = wScan;
      syncFn();
      if (warpIdx == 0) {
        const uint32_t wVal = (lane < static_cast<uint32_t>(kNWarps)) ? smemExcWarp[lane] : 0u;
        const uint32_t ws = detail::epccWarpInclusiveScan(wVal, lane);
        if (lane < static_cast<uint32_t>(kNWarps)) smemExcWarp[lane] = ws;
      }
      syncFn();
      const uint32_t warpBase = (warpIdx == 0) ? 0u : smemExcWarp[warpIdx - 1];
      excBase[stepIdx] = totalExceptions + warpBase + wScan - myExc;
      totalExceptions += smemExcWarp[kNWarps - 1];
    }
  }

  const uint32_t ex16Bytes = epccTokenEx16Bytes(kHidden, totalExceptions);
  if (ex16Bytes < kRawBytes) {
    const uint32_t allocBytes = epccAlignUp(ex16Bytes, EpccAlignBytes);
    if (tid == 0) {
      const uint32_t tokOff = atomicAdd(payloadCursor, allocBytes);
      dir[tokenIdx] = {tokOff, epccMakeDirDesc(EpccTokenMode::Ex16, ex16Bytes)};
      EpccEx16Header exHdr{};
      exHdr.nExceptions = totalExceptions;
      exHdr.baseExp = baseExp;
      *reinterpret_cast<EpccEx16Header*>(payBase + tokOff) = exHdr;
      smemTokOff = tokOff;
    }
    syncFn();
    uint8_t* outBuf = payBase + smemTokOff;
    auto* codesDst4 = reinterpret_cast<uint4*>(outBuf + EpccEx16HeaderBytes);
    auto* excDst = reinterpret_cast<uint32_t*>(outBuf + EpccEx16HeaderBytes + kBf16Bytes);

#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int vectorIdx = tid + stepIdx * NThreads;
      if (vectorIdx < kNHiddenVectors) {
        const auto* w = reinterpret_cast<const uint32_t*>(&tokenSum[stepIdx]);
        const uint8_t mask = excMasks[stepIdx];
        uint32_t packedPairs[4];
#pragma unroll
        for (int pIdx = 0; pIdx < 4; ++pIdx) {
          const int k0 = pIdx * 2;
          const int k1 = k0 + 1;
          const uint16_t c0 =
              ((mask & static_cast<uint8_t>(1u << k0)) != 0u) ? EpccEx16Escape : epccEx16EncodeWord(w[k0], baseExp);
          const uint16_t c1 =
              ((mask & static_cast<uint8_t>(1u << k1)) != 0u) ? EpccEx16Escape : epccEx16EncodeWord(w[k1], baseExp);
          packedPairs[pIdx] = static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 16u);
        }
        codesDst4[vectorIdx] = make_uint4(packedPairs[0], packedPairs[1], packedPairs[2], packedPairs[3]);

        if (mask != 0u) {
          uint32_t outPos = excBase[stepIdx];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            if ((mask & static_cast<uint8_t>(1u << k)) != 0u) excDst[outPos++] = w[k];
          }
        }
      }
    }
    if (ex16Bytes + static_cast<uint32_t>(tid) < allocBytes) {
      outBuf[ex16Bytes + static_cast<uint32_t>(tid)] = 0u;
    }
    return;
  }

  // Dense bit-exact fallback (incompressible full-entropy FP32).
  constexpr uint32_t kAllocBytes = epccAlignUp(kRawBytes, EpccAlignBytes);
  if (tid == 0) {
    const uint32_t tokOff = atomicAdd(payloadCursor, kAllocBytes);
    dir[tokenIdx] = {tokOff, epccMakeDirDesc(EpccTokenMode::Dense, kRawBytes)};
    smemTokOff = tokOff;
  }
  syncFn();
  auto* dstVec = reinterpret_cast<VecT*>(payBase + smemTokOff);
#pragma unroll
  for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
    const int vectorIdx = tid + stepIdx * NThreads;
    if (vectorIdx < kNHiddenVectors) dstVec[vectorIdx] = tokenSum[stepIdx];
  }
}

// Single-lane per-QP sub-frame header finalizer: runs independently on lane q of CTA 0 Warp 0
// as soon as QP q's tokens finish encoding (zero cross-QP synchronization!).
static __device__ __forceinline__ uint32_t epccFusedFinalizeQpFrame(uint8_t* __restrict__ frameBase,
                                                                    uint32_t* __restrict__ payloadCursor,
                                                                    uint32_t nTokens, uint32_t hidden, uint64_t epoch,
                                                                    uint32_t senderRank, uint32_t receiverRank,
                                                                    uint32_t frameCap) {
  const uint32_t dirOff = epccFusedDirOffset();
  const uint32_t payOff = (nTokens == 0u) ? EpccHeaderBytes : epccFusedPayloadOffset(nTokens);
  if (nTokens > 0u) {
    const uint32_t dirEnd = dirOff + nTokens * static_cast<uint32_t>(sizeof(EpccFusedDirEntry));
    for (uint32_t i = dirEnd; i < payOff; ++i) frameBase[i] = 0u;
  }
  const uint32_t payloadBytes = (nTokens == 0u) ? 0u : *payloadCursor;
  *payloadCursor = 0u;
  const uint32_t finalFrameBytes =
      (nTokens == 0u) ? EpccHeaderBytes : epccAlignUp(payOff + payloadBytes, EpccAlignBytes);
  EpccFusedHeader hdr{};
  hdr.magic = EpccMagic;
  hdr.version = EpccFusedVersion;
  hdr.flags = (nTokens == 0u) ? EpccFlagEmpty : 0u;
  hdr.frameBytes = finalFrameBytes;
  hdr.nTokens = nTokens;
  hdr.hidden = hidden;
  hdr.dirOffset = dirOff;
  hdr.payloadOffset = payOff;
  hdr.payloadBytes = payloadBytes;
  hdr.epoch = epoch;
  hdr.senderRank = senderRank;
  hdr.receiverRank = receiverRank;
  *reinterpret_cast<EpccFusedHeader*>(frameBase) = hdr;
  return (finalFrameBytes <= frameCap) ? finalFrameBytes : frameCap;
}

// Legacy cooperative CTA/warp finalizer wrapper (delegates to single-lane finalizer on tid == 0).
static __device__ __forceinline__ void epccFusedFinalizeFrame(uint8_t* __restrict__ frameBase,
                                                              uint32_t* __restrict__ payloadCursor,
                                                              uint32_t* __restrict__ sendBytesOut, uint32_t nTokens,
                                                              uint32_t hidden, uint64_t epoch, uint32_t senderRank,
                                                              uint32_t receiverRank, uint32_t frameCap, uint32_t tid,
                                                              uint32_t /*nThreads*/) {
  if (tid == 0u) {
    *sendBytesOut =
        epccFusedFinalizeQpFrame(frameBase, payloadCursor, nTokens, hidden, epoch, senderRank, receiverRank, frameCap);
  }
}

// Fused low-register EX16 decode + consumer callback: eliminates decodedWords[2][8] (-16 regs) and
// loadedCodes[2] (-8 regs, reloads 14 KiB codes from L1 cache), and packs 2-step warp+CTA prefix sums
// into a single uint32_t (halving CTA barriers from 4 -> 2).
template <int Hidden, int NThreads, int MaxVectorsPerThread, typename SyncFn, typename EmitVecFn>
static __device__ __forceinline__ bool epccFusedDecodeVisitEx16Cta(const uint8_t* __restrict__ exBuf, uint32_t lenBytes,
                                                                   int tid, SyncFn&& syncFn, EmitVecFn&& emitVecFn) {
  constexpr uint32_t kHidden = static_cast<uint32_t>(Hidden);
  constexpr int kNHiddenVectors = Hidden / 8;
  constexpr int kNWarps = NThreads / 32;
  constexpr uint32_t kBf16Bytes = epccTokenBf16Bytes(kHidden);

  if (lenBytes < EpccEx16HeaderBytes + kBf16Bytes || lenBytes >= epccTokenRawBytes(kHidden)) return false;
  const auto* exHdr = reinterpret_cast<const EpccEx16Header*>(exBuf);
  const uint32_t baseExp = exHdr->baseExp;
  const uint32_t nExceptions = exHdr->nExceptions;
  if (baseExp < EpccEx16MinBaseExp || baseExp > EpccEx16MaxBaseExp || nExceptions > kHidden ||
      lenBytes != epccTokenEx16Bytes(kHidden, nExceptions)) {
    return false;
  }

  const auto* codesSrc4 = reinterpret_cast<const uint4*>(exBuf + EpccEx16HeaderBytes);
  const auto* excSrc = reinterpret_cast<const uint32_t*>(exBuf + EpccEx16HeaderBytes + kBf16Bytes);
  const int warpIdx = tid >> 5;
  const uint32_t lane = static_cast<uint32_t>(tid & 31);

  auto countEscapes = [](uint4 p) -> uint32_t {
    uint32_t c = 0u;
    c += epccEx16IsEscape(static_cast<uint16_t>(p.x & 0xFFFFu)) ? 1u : 0u;
    c += epccEx16IsEscape(static_cast<uint16_t>(p.x >> 16u)) ? 1u : 0u;
    c += epccEx16IsEscape(static_cast<uint16_t>(p.y & 0xFFFFu)) ? 1u : 0u;
    c += epccEx16IsEscape(static_cast<uint16_t>(p.y >> 16u)) ? 1u : 0u;
    c += epccEx16IsEscape(static_cast<uint16_t>(p.z & 0xFFFFu)) ? 1u : 0u;
    c += epccEx16IsEscape(static_cast<uint16_t>(p.z >> 16u)) ? 1u : 0u;
    c += epccEx16IsEscape(static_cast<uint16_t>(p.w & 0xFFFFu)) ? 1u : 0u;
    c += epccEx16IsEscape(static_cast<uint16_t>(p.w >> 16u)) ? 1u : 0u;
    return c;
  };

  __shared__ uint32_t smemDecExcWarp[kNWarps];
  uint32_t excBase[MaxVectorsPerThread];
  uint32_t totalExc = 0u;

  if constexpr (MaxVectorsPerThread == 2) {
    uint32_t myExc[2] = {0u, 0u};
#pragma unroll
    for (int stepIdx = 0; stepIdx < 2; ++stepIdx) {
      const int vectorIdx = tid + stepIdx * NThreads;
      if (vectorIdx < kNHiddenVectors) myExc[stepIdx] = countEscapes(codesSrc4[vectorIdx]);
    }
    const uint32_t packedExc = myExc[0] | (myExc[1] << 16u);
    const uint32_t wScan = detail::epccWarpInclusiveScan(packedExc, lane);
    if (lane == 31u) smemDecExcWarp[warpIdx] = wScan;
    syncFn();
    if (warpIdx == 0) {
      const uint32_t wVal = (lane < static_cast<uint32_t>(kNWarps)) ? smemDecExcWarp[lane] : 0u;
      const uint32_t ws = detail::epccWarpInclusiveScan(wVal, lane);
      if (lane < static_cast<uint32_t>(kNWarps)) smemDecExcWarp[lane] = ws;
    }
    syncFn();
    const uint32_t warpBasePacked = (warpIdx == 0) ? 0u : smemDecExcWarp[warpIdx - 1];
    const uint32_t totalsPacked = smemDecExcWarp[kNWarps - 1];
    const uint32_t total0 = totalsPacked & 0xFFFFu;
    const uint32_t total1 = totalsPacked >> 16u;
    excBase[0] = (warpBasePacked & 0xFFFFu) + (wScan & 0xFFFFu) - myExc[0];
    excBase[1] = total0 + (warpBasePacked >> 16u) + (wScan >> 16u) - myExc[1];
    totalExc = total0 + total1;
  } else {
#pragma unroll
    for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
      const int vectorIdx = tid + stepIdx * NThreads;
      const uint32_t myExc = (vectorIdx < kNHiddenVectors) ? countEscapes(codesSrc4[vectorIdx]) : 0u;
      const uint32_t wScan = detail::epccWarpInclusiveScan(myExc, lane);
      if (lane == 31u) smemDecExcWarp[warpIdx] = wScan;
      syncFn();
      if (warpIdx == 0) {
        const uint32_t wVal = (lane < static_cast<uint32_t>(kNWarps)) ? smemDecExcWarp[lane] : 0u;
        const uint32_t ws = detail::epccWarpInclusiveScan(wVal, lane);
        if (lane < static_cast<uint32_t>(kNWarps)) smemDecExcWarp[lane] = ws;
      }
      syncFn();
      const uint32_t warpBase = (warpIdx == 0) ? 0u : smemDecExcWarp[warpIdx - 1];
      excBase[stepIdx] = totalExc + warpBase + wScan - myExc;
      totalExc += smemDecExcWarp[kNWarps - 1];
    }
  }
  if (totalExc != nExceptions) return false;

#pragma unroll
  for (int stepIdx = 0; stepIdx < MaxVectorsPerThread; ++stepIdx) {
    const int vectorIdx = tid + stepIdx * NThreads;
    if (vectorIdx < kNHiddenVectors) {
      const uint4 p = codesSrc4[vectorIdx];
      const uint16_t c[8] = {static_cast<uint16_t>(p.x & 0xFFFFu), static_cast<uint16_t>(p.x >> 16u),
                             static_cast<uint16_t>(p.y & 0xFFFFu), static_cast<uint16_t>(p.y >> 16u),
                             static_cast<uint16_t>(p.z & 0xFFFFu), static_cast<uint16_t>(p.z >> 16u),
                             static_cast<uint16_t>(p.w & 0xFFFFu), static_cast<uint16_t>(p.w >> 16u)};
      uint32_t excPos = excBase[stepIdx];
      uint32_t words[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        words[k] = epccEx16IsEscape(c[k]) ? excSrc[excPos++] : epccEx16DecodeWord(c[k], baseExp);
      }
      emitVecFn(stepIdx, vectorIdx, words);
    }
  }
  return true;
}

// Decode an EX16 token directly in-register across 512 threads (zero SMEM scatter!).
template <int Hidden, int NThreads, int MaxVectorsPerThread, typename SyncFn>
static __device__ __forceinline__ bool epccFusedDecodeEx16Cta(const uint8_t* __restrict__ exBuf, uint32_t lenBytes,
                                                              uint32_t (&outWords)[MaxVectorsPerThread][8], int tid,
                                                              SyncFn&& syncFn) {
  return epccFusedDecodeVisitEx16Cta<Hidden, NThreads, MaxVectorsPerThread>(
      exBuf, lenBytes, tid, static_cast<SyncFn&&>(syncFn), [&](int stepIdx, int, const uint32_t(&words)[8]) {
#pragma unroll
        for (int k = 0; k < 8; ++k) outWords[stepIdx][k] = words[k];
      });
}

// Decode an RLE token directly into sharedScratch (uint32_t[Hidden]) across all warps in the CTA
// with zero intra-loop CTA barriers (16 warps fill disjoint [startPos, endPos) ranges in parallel).
template <int Hidden, int NThreads, typename SyncFn>
static __device__ __forceinline__ bool epccFusedDecodeRleToSmem(const uint8_t* __restrict__ recBytes, uint32_t lenBytes,
                                                                uint32_t* __restrict__ dstU32, int tid,
                                                                SyncFn&& syncFn) {
  constexpr uint32_t kHidden = static_cast<uint32_t>(Hidden);
  constexpr uint32_t kNWarps = static_cast<uint32_t>(NThreads / 32);
  if (lenBytes == 0u || (lenBytes & 7u) != 0u || lenBytes >= epccTokenRawBytes(kHidden)) return false;
  const uint32_t nRuns = lenBytes >> 3u;
  const uint32_t warpIdx = static_cast<uint32_t>(tid >> 5);
  const uint32_t lane = static_cast<uint32_t>(tid & 31);

  uint32_t batchBase = 0u;
  for (uint32_t b = 0u; b < nRuns; b += 32u) {
    const uint32_t r = b + lane;
    uint32_t runLen = 0u;
    uint32_t val = 0u;
    bool badRun = false;
    if (r < nRuns) {
      runLen = epccLoadU32Safe(recBytes + r * 8u);
      val = epccLoadU32Safe(recBytes + r * 8u + 4u);
      badRun = (runLen == 0u);
    }
    if (__any_sync(0xFFFFFFFFu, badRun)) return false;
    const uint32_t scan = detail::epccWarpInclusiveScan(runLen, lane);
    const uint32_t startPos = batchBase + scan - runLen;
    const uint32_t endPos = batchBase + scan;
    batchBase = __shfl_sync(0xFFFFFFFFu, endPos, 31);
    if (batchBase > kHidden) return false;

    const uint32_t batchCount = (nRuns - b < 32u) ? (nRuns - b) : 32u;
    for (uint32_t localR = warpIdx; localR < batchCount; localR += kNWarps) {
      const uint32_t lStart = __shfl_sync(0xFFFFFFFFu, startPos, static_cast<int>(localR));
      const uint32_t lEnd = __shfl_sync(0xFFFFFFFFu, endPos, static_cast<int>(localR));
      const uint32_t lVal = __shfl_sync(0xFFFFFFFFu, val, static_cast<int>(localR));
      detail::epccFillU32Warp(dstU32, lStart, lEnd, lVal, lane);
    }
  }
  if (batchBase != kHidden) return false;
  syncFn();
  return true;
}

#endif  // defined(__CUDACC__)

}  // namespace codec
}  // namespace ep
}  // namespace mscclpp

#endif  // MSCCLPP_EP_CODEC_EPCC_FUSED_CODEC_CUH_
