# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Public data types for the expert-parallel Python API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union

import torch
import mscclpp
from mscclpp.ep._cpp import (
    CombineMode,
    DispatchDataType,
    DispatchLayout,
    MoEMode,
    NativeDispatchHandle,
    NativeQuantConfig,
)

# Quantization metadata.


@dataclass
class QuantConfig:
    """Quantization metadata associated with an activation tensor.

    Latency FP8 dispatch returns ``block_scales`` with the activation's
    leading dimensions and a format-defined final scale dimension. ``FP8_E4M3``
    uses FP32 scales per 128 elements; ``MXFP8_E4M3`` uses uint8 E8M0 scales
    per 32 elements; ``FP8_E4M3_STATIC`` uses scalar ``scale`` (or a
    ``(dispatch_scale, combine_scale)`` pair).
    """

    InputMode = NativeQuantConfig.InputMode

    format: Optional[DispatchDataType] = None
    block_scales: Optional[torch.Tensor] = None
    scale: Optional[Union[float, Tuple[float, Optional[float]]]] = None
    input_mode: NativeQuantConfig.InputMode = NativeQuantConfig.InputMode.PREQUANTIZED
    combine_format: DispatchDataType = DispatchDataType.BF16


# Communicator construction.


@dataclass
class MoECommunicatorConfig:
    """Configuration for the high-level MoE dispatch/combine API."""

    comm: Optional[mscclpp.CommGroup] = None
    device: Optional[Union[torch.device, int]] = None

    # Expert topology
    num_experts: int = 0
    num_local_experts: Optional[int] = None
    local_expert_start: Optional[int] = None

    # Model shape and capacity
    hidden_size: int = 0
    topk: int = 0
    max_tokens_per_rank: int = 0

    # Runtime mode and output layout
    mode: MoEMode = MoEMode.LATENCY
    output_layout: Optional[DispatchLayout] = None
    # Latency rank-major sentinel; None resolves to -1 when emit_local_expert_ids=True else num_experts.
    invalid_token_expert_id: Optional[int] = None

    # Quantization defaults
    quant: Optional[QuantConfig] = None

    # Launch tuning. Accepts one count or a (dispatch, combine) pair;
    # either pair entry may be None to use its mode default.
    # Both values are total grid sizes.
    num_blocks: Optional[Union[int, Tuple[Optional[int], Optional[int]]]] = None
    combine_mode: CombineMode = CombineMode.RANK_LOCAL_REDUCE
    enable_overlap: bool = False

    # Throughput receive-pool tuning (advanced)
    expert_alignment: int = 1

    # Optional rank-major / hierarchical inter-domain tuning (all defaulted)
    emit_local_expert_ids: bool = False
    qps_per_peer: int = 4
    n_tokens_per_chunk: int = 8
    combine_inter_domain_dtype: torch.dtype = torch.float32


# MLP-facing dispatch output.


@dataclass
class DispatchLayoutInfo:
    """Physical layout of dispatched tokens and optional rank/expert metadata."""

    kind: DispatchLayout
    num_tokens_per_expert: Optional[Union[torch.Tensor, List[int]]] = None
    offsets: Optional[torch.Tensor] = None
    num_tokens_per_rank: Optional[Union[torch.Tensor, List[int]]] = None


@dataclass
class DispatchOutputInfo:
    """Lightweight output metadata copied into both dispatch output and handle."""

    layout: DispatchLayoutInfo
    quant: Optional[QuantConfig] = None


@dataclass
class DispatchOutput:
    """Dispatch result consumed by the local MLP.

    ``RANK_MAJOR`` tensors alias runtime-owned registered buffers that are
    reused by every dispatch. Clone any result that must outlive the next call.
    """

    tokens: torch.Tensor
    quant: Optional[QuantConfig]
    layout: DispatchLayoutInfo
    topk_ids: Optional[torch.Tensor] = None
    weights: Optional[torch.Tensor] = None
    combine_input_buffer: Optional[torch.Tensor] = None


# Private combine-side context.


@dataclass
class _ExpertMajorCombineContext:
    """Combine context for expert-major dispatch output."""

    topk_ids: torch.Tensor
    weights: Optional[torch.Tensor]
    num_experts: int
    num_tokens: int
    hidden_size: int
    src_info: torch.Tensor
    layout_range: torch.Tensor
    native_handle: Optional[NativeDispatchHandle] = None


@dataclass
class _RankMajorCombineContext:
    """Combine context for fixed-stride rank-major output."""

    topk_ids: torch.Tensor
    weights: Optional[torch.Tensor]
    num_experts: int
    num_tokens: int
    hidden_size: int
    max_tokens_per_rank: int
    native_handle: Optional[NativeDispatchHandle] = None


@dataclass
class _ThroughputCombineContext:
    """Combine context for throughput output."""

    recv_topk_weights: Optional[torch.Tensor]
    send_head: Optional[torch.Tensor] = None
    num_tokens: int = 0
    native_handle: Optional[NativeDispatchHandle] = None


_CombineContext = Union[
    _ExpertMajorCombineContext,
    _RankMajorCombineContext,
    _ThroughputCombineContext,
]


# Opaque dispatch handles returned by dispatch() and consumed by combine().


@dataclass
class DispatchHandle:
    """Opaque dispatch metadata consumed by :meth:`MoECommunicator.combine`."""

    output_info: DispatchOutputInfo
    _context: _CombineContext
    _dispatch_cache: Optional[dict[str, Any]] = None


# Optional async/overlap configuration.


@dataclass
class OperationOverlapConfig:
    """Operation-level communication overlap controls."""

    stream: Optional[torch.cuda.Stream] = None
    wait_event: Optional[torch.cuda.Event] = None
    num_comm_sms: Optional[int] = None


@dataclass
class BlockOverlapConfig:
    """Block-level MLP/combine overlap controls."""

    block_size_m: int
    ready_signal: torch.Tensor
    ready_value: int = 1
    stream: Optional[torch.cuda.Stream] = None
    wait_event: Optional[torch.cuda.Event] = None
    num_comm_sms: Optional[int] = None


@dataclass
class OverlapConfig:
    """Mutually exclusive operation-level or block-level overlap configuration."""

    operation: Optional[OperationOverlapConfig] = None
    block: Optional[BlockOverlapConfig] = None

    def __post_init__(self) -> None:
        if (self.operation is None) == (self.block is None):
            raise ValueError("exactly one of operation or block overlap config must be set")

    @property
    def level(self) -> str:
        return "block" if self.block is not None else "op"
