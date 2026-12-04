# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Shared loader for the MSCCL++ expert-parallel Python extension."""

from __future__ import annotations

from mscclpp import mscclpp_ep_cpp as _cpp

DispatchLayout = _cpp.DispatchLayout
MoEMode = _cpp.MoEMode
CombineMode = _cpp.CombineMode
DispatchDataType = _cpp.DispatchDataType
NativeQuantConfig = _cpp.QuantConfig
NativePrepareHandle = _cpp.PrepareHandle
NativeDispatchHandle = _cpp.DispatchHandle
MoERuntime = _cpp.MoERuntime
create_moe_runtime = _cpp.create_moe_runtime
