// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_DOCA_MRC_QP_HPP_
#define MSCCLPP_DOCA_MRC_QP_HPP_

#include <memory>
#include <mscclpp/doca_rcx_types.hpp>

#include "doca_mrc_capture.hpp"

struct ibv_pd;

namespace mscclpp::detail {

// Owns native resources; captured SDK handles are borrowed until this owner is destroyed.
class DocaMrcQp {
 public:
  DocaMrcQp(ibv_pd* pd, const DocaRcxConfig& config);
  ~DocaMrcQp();
  DocaMrcQp(const DocaMrcQp&) = delete;
  DocaMrcQp& operator=(const DocaMrcQp&) = delete;
  const DocaMrcCapture& captured() const;
  void connect(const DocaRcxAddress& local, const DocaRcxAddress& remote);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mscclpp::detail

#endif  // MSCCLPP_DOCA_MRC_QP_HPP_
