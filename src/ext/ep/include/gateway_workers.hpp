// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_GATEWAY_WORKERS_HPP_
#define MSCCLPP_EP_GATEWAY_WORKERS_HPP_

#include <mscclpp/device.hpp>

namespace mscclpp::ep {

// Fused MRC gateway stage identifiers (baseline staged path uses 0..4).
inline constexpr int GatewayStageDispatchPackControl = 10;
inline constexpr int GatewayStageDispatchForwardMetadata = 11;
inline constexpr int GatewayStageDispatchStream = 12;
inline constexpr int GatewayStageCombineControlRemoteReduce = 10;
inline constexpr int GatewayStageCombineLocalFinish = 12;
inline constexpr int GatewayStageCombineExchangeLocalFinish = 13;
inline constexpr int GatewayStageCombineStream = 14;

inline constexpr int FusedDispatchMaxTargetBlocks = 128;
inline constexpr int DefaultMrcCombineWorkers = 64;

// Stripe blocks first, as in the fused hierarchical path, then groups within a block.
struct GatewayWorker {
  int first;
  int stride;

  MSCCLPP_HOST_DEVICE_INLINE GatewayWorker(int block, int blocks, int group = 0, int groups = 1)
      : first(group * blocks + block), stride(groups * blocks) {}
};

inline int clampGatewayBlocks(int blocks, int budget, int residentBlocks, int numSms, int blockLimit) {
  if (blocks < 1) blocks = 1;
  if (blocks > budget) blocks = budget;
  if (blocks > residentBlocks) blocks = residentBlocks;
  if (blocks > numSms) blocks = numSms;
  if (blockLimit > 0 && blocks > blockLimit) blocks = blockLimit;
  return blocks < 1 ? 1 : blocks;
}

inline int stagedGatewayBlocks(bool dispatch, int stage, int tokens, int capacity, int groups, int budget,
                               int residentBlocks, int numSms, int blockLimit) {
  const bool localData = stage == (dispatch ? 0 : 3);
  const bool remoteData = stage == (dispatch ? 3 : 1);
  if (!localData && !remoteData) return 1;
  const int work = localData ? tokens : capacity;
  const int blocks = work > 0 ? (work + groups - 1) / groups : 1;
  return clampGatewayBlocks(blocks, budget, residentBlocks, numSms, blockLimit);
}

inline int fusedDispatchProduceBlocks(int tokens, int budget, int residentBlocks, int numSms, int blockLimit) {
  const int work = tokens > 0 ? tokens : 1;
  return clampGatewayBlocks(work, budget, residentBlocks, numSms, blockLimit);
}

inline int fusedDispatchPackWarps(int tokens, int maxPackWarps, int budget, int residentBlocks, int numSms,
                                  int blockLimit) {
  const int maxBlocks = clampGatewayBlocks(budget, budget, residentBlocks, numSms, blockLimit);
  const int targetBlocks = maxBlocks < FusedDispatchMaxTargetBlocks ? maxBlocks : FusedDispatchMaxTargetBlocks;
  if (maxPackWarps <= 1 || tokens <= targetBlocks) return 1;
  const int needed = (tokens + targetBlocks - 1) / targetBlocks;
  return needed < maxPackWarps ? needed : maxPackWarps;
}

inline int fusedDispatchPackBlocks(int tokens, int packWarps, int budget, int residentBlocks, int numSms,
                                   int blockLimit) {
  const int workBlocks = tokens > 0 ? (tokens + packWarps - 1) / packWarps : 1;
  return clampGatewayBlocks(workBlocks, budget, residentBlocks, numSms, blockLimit);
}

inline int fusedDispatchForwardWarps(int capacity, int maxForwardWarps, int budget, int residentBlocks, int numSms,
                                     int blockLimit) {
  const int maxBlocks = clampGatewayBlocks(budget, budget, residentBlocks, numSms, blockLimit);
  const int targetBlocks = maxBlocks < FusedDispatchMaxTargetBlocks ? maxBlocks : FusedDispatchMaxTargetBlocks;
  if (maxForwardWarps <= 1 || capacity <= targetBlocks) return 1;
  const int needed = (capacity + targetBlocks - 1) / targetBlocks;
  return needed < maxForwardWarps ? needed : maxForwardWarps;
}

inline int fusedDispatchForwardBlocks(int capacity, int forwardWarps, int numRanks, int budget, int residentBlocks,
                                      int numSms, int blockLimit) {
  const int workBlocks = capacity > 0 ? (capacity + forwardWarps - 1) / forwardWarps : 1;
  const int desired = workBlocks > numRanks ? workBlocks : numRanks;
  return clampGatewayBlocks(desired, budget, residentBlocks, numSms, blockLimit);
}

inline int fusedCombineControlRemoteBlocks(int capacity, int groups, int budget, int residentBlocks, int numSms,
                                           int blockLimit) {
  const int maxBlocks = clampGatewayBlocks(budget, budget, residentBlocks, numSms, blockLimit);
  if (maxBlocks <= 1) return 1;
  const int workerBlocks = capacity > 0 ? (capacity + groups - 1) / groups : 1;
  const int desired = workerBlocks + 1;
  return desired < maxBlocks ? desired : maxBlocks;
}

inline int fusedCombineFinalizeBlocks(int tokens, int budget, int residentBlocks, int numSms, int blockLimit) {
  const int work = tokens > 0 ? tokens : 1;
  return clampGatewayBlocks(work, budget, residentBlocks, numSms, blockLimit);
}

// Worker CTA count for co-resident 1-kernel streaming Dispatch (CTA 0 = RDMA exchange,
// CTAs 1..nWorkers = Phase 1A early remote encode -> Phase 1B/2 overlapped NVLink TMA & local metadata
// -> Phase 3 post-RDMA decode/forward/remote metadata). Returns 0 if fewer than 2 SMs are resident.
inline int fusedDispatchCoResidentWorkers(int numTokens, int maxTokensPerRank, int numRanks, int budget,
                                          int residentBlocks, int numSms, int blockLimit) {
  const int maxResident = residentBlocks < numSms ? residentBlocks : numSms;
  if (maxResident <= 1) return 0;
  const int maxWorkers = maxResident - 1;
  int limit = FusedDispatchMaxTargetBlocks;
  if (blockLimit > 0 && blockLimit < limit) limit = blockLimit;
  int work = numTokens > maxTokensPerRank ? numTokens : maxTokensPerRank;
  if (numRanks > work) work = numRanks;
  if (work < 1) work = 1;
  return clampGatewayBlocks(work, budget, maxWorkers, maxWorkers, limit);
}

// Number of dedicated RDMA gateway CTAs for raw streaming Combine.
// Always 1 shared gateway CTA so all active QP lanes run converged in warp 0 (one shared
// fence.sc.sys + BlueFlame submit without cross-SM PCIe BAR contention).
inline int fusedCombineStreamGatewayBlocks(bool /*isCodec*/, int /*numQpsPerPeer*/, int /*residentBlocks*/,
                                           int /*numSms*/) {
  return 1;
}

// Worker CTA count for co-resident Combine stages (direct-fused C#1 and pipelined C#0+C#1 streaming).
// Reserves nGatewayBlocks resident SMs for RDMA/control gateway CTA(s) and defaults to
// DefaultMrcCombineWorkers (64) unless overridden by MSCCLPP_EP_MRC_COMBINE_WORKERS.
inline int fusedCombineCoResidentWorkersForGateways(int workTokens, int budget, int residentBlocks, int numSms,
                                                    int blockLimit, int combineWorkers, int nGatewayBlocks) {
  const int gwBlocks = nGatewayBlocks > 1 ? nGatewayBlocks : 1;
  const int maxResident = residentBlocks < numSms ? residentBlocks : numSms;
  if (maxResident <= gwBlocks) return 0;
  const int maxWorkers = maxResident - gwBlocks;
  int limit = combineWorkers > 0 ? combineWorkers : DefaultMrcCombineWorkers;
  if (blockLimit > 0 && blockLimit < limit) limit = blockLimit;
  const int work = workTokens > 0 ? workTokens : 1;
  return clampGatewayBlocks(work, budget, maxWorkers, maxWorkers, limit);
}

inline int fusedCombineCoResidentWorkers(int workTokens, int budget, int residentBlocks, int numSms, int blockLimit,
                                         int combineWorkers) {
  return fusedCombineCoResidentWorkersForGateways(workTokens, budget, residentBlocks, numSms, blockLimit,
                                                  combineWorkers, 1);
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
