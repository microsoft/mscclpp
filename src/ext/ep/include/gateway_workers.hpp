// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_GATEWAY_WORKERS_HPP_
#define MSCCLPP_EP_GATEWAY_WORKERS_HPP_

#include <mscclpp/device.hpp>

namespace mscclpp::ep {

// Stripe blocks first, as in the fused hierarchical path, then groups within a block.
struct GatewayWorker {
  int first;
  int stride;

  MSCCLPP_HOST_DEVICE_INLINE GatewayWorker(int block, int blocks, int group = 0, int groups = 1)
      : first(group * blocks + block), stride(groups * blocks) {}
};

inline int stagedGatewayBlocks(bool dispatch, int stage, int tokens, int capacity, int groups, int budget,
                               int residentBlocks, int numSms, int blockLimit) {
  const bool localData = stage == (dispatch ? 0 : 3);
  const bool remoteData = stage == (dispatch ? 3 : 1);
  if (!localData && !remoteData) return 1;
  const int work = localData ? tokens : capacity;
  int blocks = work > 0 ? (work + groups - 1) / groups : 1;
  if (blocks > budget) blocks = budget;
  if (blocks > residentBlocks) blocks = residentBlocks;
  if (blocks > numSms) blocks = numSms;
  if (blockLimit > 0 && blocks > blockLimit) blocks = blockLimit;
  return blocks;
}

// arrive() must join each worker's completed stores with AcqRel ordering.
// publish() runs exactly once, including when some/all workers have no tokens.
template <typename Completion>
#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE
#else
inline
#endif
    bool
    completeGatewayForwarder(Completion& completion, int workers) {
  if (completion.arrive() != workers - 1) return false;
  completion.publish();
  return true;
}

}  // namespace mscclpp::ep

#endif  // MSCCLPP_EP_GATEWAY_WORKERS_HPP_
