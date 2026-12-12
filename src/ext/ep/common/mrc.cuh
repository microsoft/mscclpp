// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EP_COMMON_MRC_CUH_
#define MSCCLPP_EP_COMMON_MRC_CUH_

#include "config.hpp"
#include "device_context.hpp"
#include "mrc_exchange.hpp"

namespace mscclpp::ep {

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && defined(MSCCLPP_GPUNETIO_SDK)
struct MrcGatewayAdapter {
  static_assert(MrcMaxWindowDepth <= detail::GpuNetIoImmediateDeviceHandle::compactWindow);
  MrcChannelDeviceHandle* channels;
  int numChannels;
  uint64_t* received;
  uint64_t* completed;
  size_t counterOffset;
  uint64_t pending[MaxQpsPerPeer] = {};

  MSCCLPP_DEVICE_INLINE int width() const { return numChannels; }
  MSCCLPP_DEVICE_INLINE void begin() {
    channels[0].signal();
    channels[0].wait();
    channels[0].flush();
  }
  MSCCLPP_DEVICE_INLINE void post(int q, size_t destination, size_t source, size_t bytes) {
    detail::immediateRequire(pending[q] < MrcMaxWindowDepth && completed[q] < UINT64_MAX - pending[q],
                             "MRC gateway sequence/depth exhausted");
    channels[q].putWithAccumulate(destination, source, bytes, counterOffset + q * sizeof(uint64_t), 1);
    ++pending[q];
  }
  MSCCLPP_DEVICE_INLINE void progress() {
    for (int q = 0; q < numChannels; ++q) channels[q].pollAccumulates();
  }
  MSCCLPP_DEVICE_INLINE void finish(int count) {
    int64_t spins = 0;
    while (true) {
      bool ready = true;
      for (int q = 0; q < count; ++q) {
        const bool acknowledged = channels[q].pollAccumulates();
        const bool visible =
            atomicLoad<uint64_t, scopeSystem>(received + q, memoryOrderAcquire) >= completed[q] + pending[q];
        ready = ready && acknowledged && visible;
      }
      if (ready) break;
      detail::immediateRequire(++spins != 100000000, "MRC gateway receive timeout");
    }
    for (int q = 0; q < count; ++q) {
      channels[q].flushAccumulates();
      completed[q] += pending[q];
      pending[q] = 0;
    }
  }
};

// Only thread zero owns every QP (including consistency QPs). Both peers post
// identical bounded windows over disjoint fixed-capacity slices. Per-QP monotonic
// counters prevent faster QPs/future windows from satisfying a slower QP.
MSCCLPP_DEVICE_INLINE void exchangeMrcGateway(const DeviceContext* context, bool dispatch) {
  const auto& gateway = context->hierarchicalCtx_;
  const TransportView transport(context);
  auto* received = gateway.dispatchControl_->mrcReceived;
  const int numChannels = gateway.portChannelCtx_->numQpsPerPeer;
  MrcGatewayAdapter adapter{gateway.portChannelCtx_->mrcChannels + gateway.gatewayRank_ * numChannels, numChannels,
                            received, gateway.mrcCompleted_, transport.symmetricOffset(received)};
  if (dispatch) {
    exchangeMrcBatches(adapter, transport.symmetricOffset(&gateway.dispatchControl_->recvHeader),
                       transport.symmetricOffset(&gateway.dispatchControl_->sendHeader),
                       sizeof(InterDomainDispatchHeader));
  }
  const size_t tokenBytes =
      dispatch ? InterDomainDispatchPayload::stride(gateway.hidden_, gateway.topk_)
               : static_cast<size_t>(gateway.hidden_) *
                     (gateway.combineInterDomainDtype_ == DataType::BFLOAT16 ? sizeof(Bf16) : sizeof(float));
  exchangeMrcBatches(adapter,
                     transport.symmetricOffset(dispatch ? gateway.dispatchRecvBuffer_ : gateway.combineRecvBuffer_),
                     transport.symmetricOffset(dispatch ? gateway.dispatchSendBuffer_ : gateway.combineSendBuffer_),
                     static_cast<size_t>(gateway.maxTokensPerRank_) * tokenBytes, gateway.mrcWindowDepth_);
  auto* signals = dispatch ? gateway.dispatchControl_->qpSignals : gateway.combineControl_->qpSignals;
  const int chunks = configCellDiv(gateway.maxTokensPerRank_, gateway.nTokensPerChunk_);
  for (int q = 0; q < numChannels; ++q) {
    atomicStore<uint64_t, scopeSystem>(signals + q, configCellDiv(chunks > q ? chunks - q : 0, numChannels),
                                       memoryOrderRelease);
  }
}

MSCCLPP_DEVICE_INLINE void finishMrcGateway(const DeviceContext* context) {
  const TransportView transport(context);
  const int peer = static_cast<int>(threadIdx.x);
  if (peer < transport.numRanks_ && !transport.isSelf(peer) && transport.isIntraDomainPeer(peer)) {
    transport.baseMemoryChannels_[peer].signal();
    transport.baseMemoryChannels_[peer].wait();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    auto channel = transport.portChannelCtx_
                       ->mrcChannels[context->hierarchicalCtx_.gatewayRank_ * transport.portChannelCtx_->numQpsPerPeer];
    channel.signal();
    channel.wait();
    channel.flush();
  }
}
#endif

}  // namespace mscclpp::ep

#endif  // MSCCLPP_EP_COMMON_MRC_CUH_
