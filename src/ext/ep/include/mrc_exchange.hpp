// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_MRC_EXCHANGE_HPP_
#define MSCCLPP_EP_MRC_EXCHANGE_HPP_

#include <cstddef>
#include <mscclpp/device.hpp>

namespace mscclpp::ep {

inline constexpr size_t MrcChunkBytes = 256 * 1024;
inline constexpr int MrcMaxWindowDepth = 8;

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
