// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_MRC_HINTS_HPP_
#define MSCCLPP_MRC_HINTS_HPP_

#include <cstdint>
#include <limits>
#include <mscclpp/core.hpp>
#include <optional>

namespace mscclpp::detail {

// The native plugin's version-1 vendor ABI. Reserved bytes and the rest of the
// SDK's vendor_cfg array remain zero; rates use provider units, not bits/s.
struct MrcCcHint {
  uint8_t version;
  uint8_t reserved[3];
  uint32_t initRate;
  uint32_t minRate;
  uint32_t maxRate;
};
static_assert(sizeof(MrcCcHint) == 16);

inline std::optional<MrcCcHint> makeMrcCcHint(const EndpointConfig::Mrc& options, int numQpsPerPeer = 1) {
  if (!options.qpHintEnable) return std::nullopt;
  if (numQpsPerPeer <= 0) {
    throw Error("MRC QP hint requires a positive QP count", ErrorCode::InvalidUsage);
  }
  const auto initRate = options.ccInitRate;
  const auto minRate = options.ccMinRate / numQpsPerPeer;
  const auto maxRate = options.ccMaxRate;
  constexpr auto max = std::numeric_limits<uint32_t>::max();
  if (initRate < 0 || options.ccMinRate < 0 || maxRate < 0 || initRate > max || maxRate > max || minRate > max) {
    throw Error("MRC CC rates must be nonnegative and fit uint32_t per QP", ErrorCode::InvalidUsage);
  }
  MrcCcHint hint{};
  if (initRate || minRate || maxRate) {
    hint.version = 1;
    hint.initRate = static_cast<uint32_t>(initRate);
    hint.minRate = static_cast<uint32_t>(minRate);
    hint.maxRate = static_cast<uint32_t>(maxRate);
  }
  return hint;
}

}  // namespace mscclpp::detail

#endif  // MSCCLPP_MRC_HINTS_HPP_