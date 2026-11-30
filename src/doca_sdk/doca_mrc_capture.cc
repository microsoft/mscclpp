// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "doca_mrc_capture.hpp"

#include <dlfcn.h>
#include <doca_verbs.h>

#include <cstdio>

namespace {
thread_local bool active = false;
thread_local mscclpp::detail::DocaMrcCapture record;
}  // namespace

extern "C" int mscclpp_doca_mrc_capture_begin() {
  if (active) return -1;
  record = {};
  active = true;
  return 0;
}

extern "C" int mscclpp_doca_mrc_capture_end(mscclpp::detail::DocaMrcCapture* result) {
  if (!active || !result) return -1;
  *result = record;
  active = false;
  record = {};
  return 0;
}

extern "C" doca_error_t doca_verbs_qp_create(doca_verbs_context* context, doca_verbs_qp_init_attr* attr,
                                             doca_verbs_qp** qp) {
  static auto create =
      reinterpret_cast<decltype(&doca_verbs_qp_create)>(dlvsym(RTLD_NEXT, "doca_verbs_qp_create", "EXPERIMENTAL"));
  if (!create) {
    std::fprintf(stderr, "Native-MRC QP capture cannot resolve doca_verbs_qp_create@EXPERIMENTAL\n");
    return DOCA_ERROR_NOT_SUPPORTED;
  }
  const auto status = create(context, attr, qp);
  if (active && status == DOCA_SUCCESS && qp && *qp) {
    ++record.count;
    record.context = context;
    record.qp = *qp;
    record.sendCq = doca_verbs_qp_init_attr_get_send_cq(attr);
    record.recvCq = doca_verbs_qp_init_attr_get_receive_cq(attr);
    record.qpn = doca_verbs_qp_get_qpn(*qp);
    record.type = doca_verbs_qp_init_attr_get_qp_type(attr);
    record.external = doca_verbs_qp_init_attr_get_external_datapath_en(attr);
  }
  return status;
}
