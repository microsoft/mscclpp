// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_MRC_SETTINGS_HPP_
#define MSCCLPP_EP_MRC_SETTINGS_HPP_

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

}  // namespace mscclpp::ep

#endif  // MSCCLPP_EP_MRC_SETTINGS_HPP_
