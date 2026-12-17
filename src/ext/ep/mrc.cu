// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "common/mrc.cuh"
#include "kernels.hpp"

namespace mscclpp::ep {
namespace {
template <bool Direct, bool Codec, bool Pdl = false>
__global__ __launch_bounds__((Direct && Codec) ? 128 : 32,
                             1) void dispatchGatewayExchangeKernel(const DeviceContext* context) {
#if defined(MSCCLPP_GPUNETIO_SDK) && defined(USE_IBVERBS)
  if constexpr (Direct && Codec) {
    exchangeMrcGatewayDirectDispatchCodec<Pdl>(context);
  } else if constexpr (Direct && Pdl) {
    exchangeMrcGatewayDirectDispatchPdl(context);
  } else if constexpr (Direct) {
    exchangeMrcGatewayDirect(context, true);
  } else {
    if (threadIdx.x == 0) {
      exchangeMrcGateway(context, true);
    }
  }
#else
  (void)context;
  MSCCLPP_ASSERT_DEVICE(false, "MRC EP requires the SDK provider");
  __trap();
#endif
}

template <typename KernelFn>
void launchDispatchExchangeWithPdl(KernelFn kernel, const DeviceContext* devicePtr, cudaStream_t stream,
                                   unsigned int blockThreads = 32) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(1);
  config.blockDim = dim3(blockThreads);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  config.attrs = &attr;
  config.numAttrs = 1;
  MSCCLPP_CUDATHROW(cudaLaunchKernelEx(&config, kernel, devicePtr));
#else
  kernel<<<1, blockThreads, 0, stream>>>(devicePtr);
  MSCCLPP_CUDATHROW(cudaGetLastError());
#endif
}

__global__ void combineGatewayExchangeKernel(const DeviceContext* context) {
#if defined(MSCCLPP_GPUNETIO_SDK) && defined(USE_IBVERBS)
  if (context->hierarchicalCtx_.mrcDirectExchange_) {
    exchangeMrcGatewayDirect(context, false);
  } else if (threadIdx.x == 0) {
    exchangeMrcGateway(context, false);
  }
#else
  (void)context;
  MSCCLPP_ASSERT_DEVICE(false, "MRC EP requires the SDK provider");
  __trap();
#endif
}

__global__ void combineGatewayFinishKernel(const DeviceContext* context) {
#if defined(MSCCLPP_GPUNETIO_SDK) && defined(USE_IBVERBS)
  finishMrcGateway(context);
#else
  (void)context;
  MSCCLPP_ASSERT_DEVICE(false, "MRC EP requires the SDK provider");
  __trap();
#endif
}
}  // namespace

void launchMrcGatewayExchange(const DeviceContext& context, bool dispatch, cudaStream_t stream) {
  if (dispatch) {
    if (context.hierarchicalCtx_.mrcDirectExchange_) {
      if (context.hierarchicalCtx_.mrcDispatchPdl_) {
        if (context.hierarchicalCtx_.mrcDispatchCodec_) {
          launchDispatchExchangeWithPdl(dispatchGatewayExchangeKernel<true, true, true>, context.devicePtr_, stream,
                                        128);
        } else {
          launchDispatchExchangeWithPdl(dispatchGatewayExchangeKernel<true, false, true>, context.devicePtr_, stream);
        }
        return;
      }
      if (context.hierarchicalCtx_.mrcDispatchCodec_) {
        dispatchGatewayExchangeKernel<true, true><<<1, 128, 0, stream>>>(context.devicePtr_);
      } else {
        dispatchGatewayExchangeKernel<true, false><<<1, 32, 0, stream>>>(context.devicePtr_);
      }
    } else {
      dispatchGatewayExchangeKernel<false, false><<<1, 32, 0, stream>>>(context.devicePtr_);
    }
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
