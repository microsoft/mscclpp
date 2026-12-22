# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""MSCCL++ Python API."""

from functools import wraps
import os
import warnings


from ._version import __version__, __commit_id__

if os.environ.get("MSCCLPP_HOME", None) is None:
    os.environ["MSCCLPP_HOME"] = os.path.abspath(os.path.dirname(__file__))

# Parse the version
version = {
    "version": __version__,
    "git_commit": __commit_id__,
}

from ._core import *

from ._mscclpp import (
    CppDevice as Device,
    CppDeviceType as DeviceType,
    CppCommunicator as Communicator,
    CppConnection as Connection,
    connect_nvls_collective,
    CppEndpointConfig as EndpointConfig,
    CppEndpointConfigRdma as EndpointConfigRdma,
    CppEndpointConfigIb as EndpointConfigIb,
    CppEndpointConfigMrc as EndpointConfigMrc,
    CppRdmaProtocol as RdmaProtocol,
    CppRdmaMode as RdmaMode,
    CppIbMode as IbMode,
    CppFifo as Fifo,
    CppSemaphore as Semaphore,
    CppHost2DeviceSemaphore as Host2DeviceSemaphore,
    CppPortDevice2DeviceSemaphore as PortDevice2DeviceSemaphore,
    CppHost2HostSemaphore as Host2HostSemaphore,
    cpp_numa as numa,
    CppProxyService as ProxyService,
    CppRegisteredMemory as RegisteredMemory,
    CppPortChannel as PortChannel,
    CppMemoryChannel as MemoryChannel,
    CppMemoryDevice2DeviceSemaphore as MemoryDevice2DeviceSemaphore,
    CppTcpBootstrap as TcpBootstrap,
    CppTransport as Transport,
    CppTransportFlags as TransportFlags,
    CppDataType as DataType,
    CppErrorCode as ErrorCode,
    CppExecutor as Executor,
    CppExecutionPlan as ExecutionPlan,
    CppPacketType as PacketType,
    CppRawGpuBuffer as RawGpuBuffer,
    CppReduceOp as ReduceOp,
    env,
    is_bulk_supported,
    is_nvls_supported,
    cpp_npkit as npkit,
)

__all__ = [
    "Device",
    "DeviceType",
    "Communicator",
    "Connection",
    "connect_nvls_collective",
    "EndpointConfig",
    "EndpointConfigRdma",
    "EndpointConfigIb",
    "EndpointConfigMrc",
    "RdmaProtocol",
    "RdmaMode",
    "IbMode",
    "ErrorCode",
    "Fifo",
    "Semaphore",
    "Host2DeviceSemaphore",
    "PortDevice2DeviceSemaphore",
    "Host2HostSemaphore",
    "numa",
    "ProxyService",
    "RegisteredMemory",
    "PortChannel",
    "MemoryChannel",
    "MemoryDevice2DeviceSemaphore",
    "TcpBootstrap",
    "Transport",
    "TransportFlags",
    "DataType",
    "Executor",
    "ExecutionPlan",
    "PacketType",
    "RawGpuBuffer",
    "ReduceOp",
    "env",
    "version",
    "is_bulk_supported",
    "is_nvls_supported",
    "alloc_shared_physical_cuda",
    "npkit",
    # Version information
    "__version__",
    "get_include",
    "get_lib",
    # Python API
    "Algorithm",
    "AlgorithmCollection",
    "CommGroup",
    "GpuBuffer",
    "GpuBufferGranularity",
]


def get_include() -> str:
    """Return the directory that contains the MSCCL++ headers."""
    return os.path.join(os.path.dirname(__file__), "include")


def get_lib() -> str:
    """Return the directory that contains the MSCCL++ libraries."""
    return os.path.join(os.path.dirname(__file__), "lib")


def deprecated(new_cls):
    def decorator(old_cls):
        @wraps(old_cls)
        def wrapper(*args, **kwargs):
            warnings.warn(
                f"{old_cls.__name__} is deprecated, use {new_cls.__name__} instead.",
                DeprecationWarning,
            )
            return new_cls(*args, **kwargs)

        return wrapper

    return decorator


compile: DslCompiler = DslCompiler()
compile_native: NativeCodeCompiler = NativeCodeCompiler()
