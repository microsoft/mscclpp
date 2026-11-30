// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_DOCA_MRC_CAPTURE_HPP_
#define MSCCLPP_DOCA_MRC_CAPTURE_HPP_

#include <cstdint>

struct doca_verbs_context;
struct doca_verbs_qp;
struct doca_verbs_cq;

namespace mscclpp::detail {

struct DocaMrcCapture {
  unsigned count = 0;
  doca_verbs_context* context = nullptr;
  doca_verbs_qp* qp = nullptr;
  doca_verbs_cq* sendCq = nullptr;
  doca_verbs_cq* recvCq = nullptr;
  uint32_t qpn = 0;
  uint32_t type = 0;
  uint8_t external = 0;
};

}  // namespace mscclpp::detail

extern "C" int mscclpp_doca_mrc_capture_begin();
extern "C" int mscclpp_doca_mrc_capture_end(mscclpp::detail::DocaMrcCapture* result);

#endif  // MSCCLPP_DOCA_MRC_CAPTURE_HPP_
