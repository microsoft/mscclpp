// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_MRC_HPP_
#define MSCCLPP_EP_MRC_HPP_

#include <array>
#include <cstdio>
#include <exception>
#include <mscclpp/core.hpp>
#include <string>
#include <vector>

#include "exception.hpp"

namespace mscclpp::ep {

template <typename F>
void gatewayStage(Communicator& communicator, bool collective, const char* stage, F&& operation) {
  if (!collective) {
    operation();
    return;
  }
  std::array<char, 1024> error{};
  try {
    operation();
  } catch (const std::exception& exception) {
    const char* msg = exception.what();
    std::snprintf(error.data(), error.size(), "%s", (msg != nullptr && msg[0] != '\0') ? msg : "unknown error");
  } catch (...) {
    std::snprintf(error.data(), error.size(), "unknown non-std exception");
  }
  auto bootstrap = communicator.bootstrap();
  std::vector<decltype(error)> errors(bootstrap->getNranks());
  errors[bootstrap->getRank()] = error;
  bootstrap->allGather(errors.data(), sizeof(error));
  for (size_t rank = 0; rank < errors.size(); ++rank) {
    if (errors[rank][0]) {
      EP_THROW(std::string("MRC gateway ") + stage + " failed on rank " + std::to_string(rank) + ": " +
               errors[rank].data());
    }
  }
}

}  // namespace mscclpp::ep

#endif  // MSCCLPP_EP_MRC_HPP_
