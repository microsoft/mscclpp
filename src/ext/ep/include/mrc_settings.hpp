// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_MRC_SETTINGS_HPP_
#define MSCCLPP_EP_MRC_SETTINGS_HPP_

#include <cstdint>
#include <cstring>

#include "mrc_exchange.hpp"

namespace mscclpp::ep {

// Keep parsing independent of CUDA so invalid policies can be tested on the host.
inline int parseMrcReceiveVisibility(const char* setting) {
  if (setting == nullptr || std::strcmp(setting, "explicit") == 0) return 0;
  if (std::strcmp(setting, "implicit") == 0) return 1;
  return -1;
}

inline int parseMrcWindowDepth(const char* setting) {
  if (setting == nullptr) return 1;
  if (setting[0] >= '1' && setting[0] <= '0' + MrcMaxWindowDepth && setting[1] == '\0') {
    return setting[0] - '0';
  }
  return -1;
}

inline int parseMrcExchangeMode(const char* setting) {
  if (setting == nullptr || std::strcmp(setting, "windowed") == 0) return 0;
  if (std::strcmp(setting, "direct") == 0) return 1;
  if (std::strcmp(setting, "direct-fused") == 0) return 2;
  return -1;
}

// Zero means automatic; a positive limit can retain the original one-CTA data path.
inline int parseMrcWorkerBlocks(const char* setting) {
  if (setting == nullptr) return 0;
  if (*setting == '\0') return -1;
  int blocks = 0;
  for (const char* p = setting; *p; ++p) {
    if (*p < '0' || *p > '9') return -1;
    blocks = blocks * 10 + (*p - '0');
    if (blocks > 128) return -1;
  }
  return blocks > 0 ? blocks : -1;
}

inline int parseMrcBinaryFlag(const char* setting) {
  if (setting == nullptr || std::strcmp(setting, "0") == 0) return 0;
  if (std::strcmp(setting, "1") == 0) return 1;
  return -1;
}

inline int parseMrcFused(const char* setting) { return parseMrcBinaryFlag(setting); }

inline int parseMrcFinishRdmaBarrier(const char* setting) { return parseMrcBinaryFlag(setting); }

inline int parseMrcCombineStream(const char* setting) { return parseMrcBinaryFlag(setting); }

inline int parseMrcDispatchStream(const char* setting) { return parseMrcBinaryFlag(setting); }

inline int parseMrcDispatchPdl(const char* setting) { return parseMrcBinaryFlag(setting); }

// Zero means automatic (64 workers for co-resident combine); positive integer in [1, 128] overrides.
inline int parseMrcCombineWorkers(const char* setting) { return parseMrcWorkerBlocks(setting); }

inline int parseMrcDispatchCodec(const char* setting) { return parseMrcBinaryFlag(setting); }

// Minimum frame bytes per active QP for adaptive Dispatch MRC exchange (default 65536).
// 0 disables adaptation and always uses all configured QPs; [1, 1<<30] sets the per-QP byte threshold.
inline int parseMrcDispatchMinBytesPerQp(const char* setting) {
  if (setting == nullptr) return static_cast<int>(MrcDirectTinyFrameBytes);
  if (*setting == '\0') return -1;
  constexpr int64_t kMaxThreshold = 1LL << 30;
  int64_t value = 0;
  for (const char* p = setting; *p; ++p) {
    if (*p < '0' || *p > '9') return -1;
    value = value * 10 + (*p - '0');
    if (value > kMaxThreshold) return -1;
  }
  return static_cast<int>(value);
}

// 0 = off (exact FP32 unless BF16 requested), 1 = exact FP32 EPC-C-EX16 codec ("1"/"ex16"),
// 2 = opt-in BF16 inter-domain partial-sum transport ("bf16").
inline int parseMrcCombineCodec(const char* setting) {
  if (setting == nullptr || std::strcmp(setting, "0") == 0) return 0;
  if (std::strcmp(setting, "1") == 0 || std::strcmp(setting, "ex16") == 0) return 1;
  if (std::strcmp(setting, "bf16") == 0) return 2;
  return -1;
}

inline int parseMrcCombineBf16(const char* setting) { return parseMrcBinaryFlag(setting); }

inline bool resolveMrcCombineInterDomainBf16(bool ctorBf16, int combineCodec, int combineBf16) {
  return ctorBf16 || combineCodec == 2 || combineBf16 == 1;
}

// 0 = auto (1 for BF16, 4 for FP32); explicit 1, 2, or 4 overrides raw streaming Combine sub-waves per QP.
inline int parseMrcCombineSubWaves(const char* setting) {
  if (setting == nullptr || std::strcmp(setting, "0") == 0 || std::strcmp(setting, "auto") == 0) return 0;
  if (std::strcmp(setting, "1") == 0) return 1;
  if (std::strcmp(setting, "2") == 0) return 2;
  if (std::strcmp(setting, "4") == 0) return 4;
  return -1;
}

inline int resolveMrcCombineSubWaves(int requested, bool isBf16) {
  if (requested == 1 || requested == 2 || requested == 4) return requested;
  return isBf16 ? 1 : 4;
}

// Wave-pipelined Phase 1 token-slicing factor on SW=1 raw streaming Combine:
// 0 = off (per-QP unsliced baseline), 1 = default (per-QP unsliced, zero slicing overhead),
// 2 = 2-way slicing (Stage A packs QPs 0+1 at 2 CTAs/token, Stage B packs QPs 2+3).
inline int parseMrcCombineWaveSplits(const char* setting) {
  if (setting == nullptr || std::strcmp(setting, "1") == 0) return 1;
  if (std::strcmp(setting, "0") == 0) return 0;
  if (std::strcmp(setting, "2") == 0) return 2;
  return -1;
}

// Opt-in zero-overhead %globaltimer Combine phase profiler (0 = off, 1 = on).
inline int parseMrcCombineProfile(const char* setting) { return parseMrcBinaryFlag(setting); }

// Explicit-visibility LL16 payload threshold in bytes for EP (default 24 KiB = 24576).
// 0 disables LL16 and uses M6 BlueFlame + DUMP for all sizes; [1, MrcDirectTinyFrameBytes] sets the byte cap.
inline int parseMrcLl16Threshold(const char* setting) {
  constexpr int kDefaultLl16Threshold = 24576;
  if (setting == nullptr) return kDefaultLl16Threshold;
  if (*setting == '\0') return -1;
  constexpr int64_t kMaxThreshold = static_cast<int64_t>(MrcDirectTinyFrameBytes);
  int64_t value = 0;
  for (const char* p = setting; *p; ++p) {
    if (*p < '0' || *p > '9') return -1;
    value = value * 10 + (*p - '0');
    if (value > kMaxThreshold) return -1;
  }
  return static_cast<int>(value);
}

}  // namespace mscclpp::ep

#endif  // MSCCLPP_EP_MRC_SETTINGS_HPP_
