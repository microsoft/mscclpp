// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "common/mrc.cuh"
#include "kernels.hpp"

namespace mscclpp::ep {
namespace {
__global__ void dispatchGatewayExchangeKernel(const DeviceContext* context) {
#if defined(MSCCLPP_GPUNETIO_SDK) && defined(USE_IBVERBS)
  if (threadIdx.x == 0) exchangeMrcGateway(context, true);
#else
  (void)context;
  MSCCLPP_ASSERT_DEVICE(false, "MRC EP requires the SDK provider");
#endif
}

__global__ void combineGatewayExchangeKernel(const DeviceContext* context) {
#if defined(MSCCLPP_GPUNETIO_SDK) && defined(USE_IBVERBS)
  if (threadIdx.x == 0) exchangeMrcGateway(context, false);
#else
  (void)context;
  MSCCLPP_ASSERT_DEVICE(false, "MRC EP requires the SDK provider");
#endif
}

__global__ void combineGatewayFinishKernel(const DeviceContext* context) {
#if defined(MSCCLPP_GPUNETIO_SDK) && defined(USE_IBVERBS)
  finishMrcGateway(context);
#else
  (void)context;
  MSCCLPP_ASSERT_DEVICE(false, "MRC EP requires the SDK provider");
#endif
}
}  // namespace

void launchMrcGatewayExchange(const DeviceContext& context, bool dispatch, cudaStream_t stream) {
  if (dispatch) {
    dispatchGatewayExchangeKernel<<<1, 32, 0, stream>>>(context.devicePtr_);
  } else {
    combineGatewayExchangeKernel<<<1, 32, 0, stream>>>(context.devicePtr_);
  }
  MSCCLPP_CUDATHROW(cudaGetLastError());
}

void launchMrcGatewayFinish(const DeviceContext& context, cudaStream_t stream) {
  combineGatewayFinishKernel<<<1, 128, 0, stream>>>(context.devicePtr_);
  MSCCLPP_CUDATHROW(cudaGetLastError());
}
}  // namespace mscclpp::ep
