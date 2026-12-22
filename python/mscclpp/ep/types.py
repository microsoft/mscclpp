# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Public configuration, GPU metadata, and opaque operation handles."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Tuple, Union

import torch

from mscclpp import CommGroup

from . import _cpp
from ._cpp import CombineMode, DispatchDataType, DispatchLayout, MoEMode, NativeQuantConfig

LATENCY_HIDDEN_SIZES = frozenset(
    {
        256,
        512,
        768,
        1024,
        1280,
        1536,
        1792,
        2048,
        2560,
        4096,
        4352,
        5120,
        5376,
        6656,
        7168,
        8192,
        8704,
        9216,
    }
)


@dataclass
class QuantConfig:
    """Payload format and optional quantization scales.

    ``FP8_E4M3`` uses one FP32 scale per 128 hidden elements.
    For EXPERT_MAJOR FP8 dispatch, latency quantizes BF16 input
    and returns scales with logical shape ``[local_expert, row, hidden // 128]``
    and transposed physical storage. Throughput FP8 dispatch requires contiguous
    input scales with shape ``[num_tokens, hidden // 128]``.
    Latency RANK_MAJOR ``FP8_E4M3_STATIC`` uses ``scale``, either a scalar
    multiplier or a ``(dispatch_scale, combine_scale)`` pair: values are stored
    as E4M3 after multiplication by the scale. ``input_mode`` selects externally
    quantized E4M3 input or fused BF16 quantization inside dispatch.
    Rank-major combine input defaults to BF16. Set ``combine_format`` to
    ``FP8_E4M3_STATIC`` for static-FP8 dispatch to consume MM2 output stored as
    E4M3(real * combine_scale); combine dequantizes it with ``combine_scale``,
    defaulting to the dispatch scale when ``scale`` is a scalar or
    ``combine_scale`` is ``None``.
    MXFP8 E4M3 uses one uint8 E8M0 scale per 32 hidden elements. Latency
    RANK_MAJOR MXFP8 quantizes BF16 input and returns contiguous scales with shape
    ``[rank, row, hidden // 32]``.
    Throughput MXFP8 takes prequantized E4M3 input and contiguous uint8 E8M0
    ``block_scales`` of shape ``[num_tokens, hidden // 32]``. Output scales
    have shape ``tokens.shape[:-1] + (hidden // 32,)`` in either throughput layout.
    BF16 dispatch does not use scales.
    """

    InputMode = NativeQuantConfig.InputMode

    format: Optional[DispatchDataType] = None
    block_scales: Optional[torch.Tensor] = None
    scale: Optional[Union[float, Tuple[Optional[float], Optional[float]]]] = None
    input_mode: NativeQuantConfig.InputMode = NativeQuantConfig.InputMode.PREQUANTIZED
    combine_format: DispatchDataType = DispatchDataType.BF16


@dataclass(frozen=True)
class MoECommunicatorConfig:
    """Fixed runtime configuration, which must agree across participating ranks.

    Experts are partitioned evenly into contiguous rank-local ranges.
    ``num_blocks`` is ``(dispatch_grid_blocks, combine_grid_blocks)``. A scalar
    ``N`` sets the dispatch grid to ``N`` blocks. Latency dispatch reserves two
    of those blocks for control, so combine uses the remaining ``N - 2`` worker
    blocks; throughput uses ``N`` blocks for both operations. Either entry of a
    pair may be ``None`` for its mode default. ``quant`` supplies a default
    which a dispatch's explicit quant config overrides.
    """

    comm: CommGroup
    num_experts: int
    hidden_size: int
    topk: int
    max_tokens_per_rank: int
    num_local_experts: int = field(init=False)
    local_expert_start: int = field(init=False)
    device: Optional[torch.device] = None
    mode: MoEMode = MoEMode.LATENCY
    output_layout: Optional[DispatchLayout] = None
    invalid_token_expert_id: Optional[int] = None
    quant: Optional[QuantConfig] = None
    num_blocks: Optional[Union[int, Tuple[Optional[int], Optional[int]]]] = None
    combine_mode: CombineMode = CombineMode.RANK_LOCAL_REDUCE
    emit_local_expert_ids: bool = False
    qps_per_peer: int = 4
    n_tokens_per_chunk: int = 8
    combine_inter_domain_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        """Validate and resolve configuration for the communicator and CUDA device."""
        from .utils import resolve_num_blocks, validate_quant

        for name in ("num_experts", "hidden_size", "topk", "max_tokens_per_rank", "qps_per_peer", "n_tokens_per_chunk"):
            value = getattr(self, name)
            if type(value) is not int or not 0 < value < (1 << 31):
                raise ValueError(f"{name} must be a positive int32")
        if self.topk > 16:
            raise ValueError("topk must be in [1, 16]")
        if not 1 <= self.qps_per_peer <= 4:
            raise ValueError("qps_per_peer must be in [1, 4]")
        if not 1 <= self.n_tokens_per_chunk <= 128:
            raise ValueError("n_tokens_per_chunk must be in [1, 128]")
        if not isinstance(self.mode, MoEMode):
            raise TypeError("mode must be a MoEMode")
        if not isinstance(self.combine_mode, CombineMode):
            raise TypeError("combine_mode must be a CombineMode")
        if type(self.emit_local_expert_ids) is not bool:
            raise TypeError("emit_local_expert_ids must be a bool")
        if not isinstance(self.combine_inter_domain_dtype, torch.dtype):
            raise TypeError("combine_inter_domain_dtype must be a torch.dtype")
        if self.combine_inter_domain_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("combine_inter_domain_dtype must be torch.float32 or torch.bfloat16")
        latency = self.mode == MoEMode.LATENCY
        layout = self.output_layout
        if layout is None:
            layout = DispatchLayout.EXPERT_MAJOR if latency else DispatchLayout.TOKEN_MAJOR
        if not isinstance(layout, DispatchLayout):
            raise TypeError("output_layout must be a DispatchLayout")
        supported = (
            (DispatchLayout.EXPERT_MAJOR, DispatchLayout.RANK_MAJOR)
            if latency
            else (DispatchLayout.TOKEN_MAJOR, DispatchLayout.RANK_MAJOR)
        )
        if layout not in supported:
            raise ValueError("output_layout is unsupported for the selected mode")
        if self.emit_local_expert_ids and (not latency or layout != DispatchLayout.RANK_MAJOR):
            raise ValueError("emit_local_expert_ids requires latency RANK_MAJOR dispatch")
        if not latency and self.combine_mode != CombineMode.RANK_LOCAL_REDUCE:
            raise ValueError("THROUGHPUT supports only RANK_LOCAL_REDUCE combine")
        if latency:
            if self.hidden_size not in LATENCY_HIDDEN_SIZES:
                supported_sizes = ", ".join(str(size) for size in sorted(LATENCY_HIDDEN_SIZES))
                raise ValueError(f"latency hidden_size must be one of {supported_sizes}")
        elif self.hidden_size % 8:
            raise ValueError("throughput combine requires 16-byte-aligned BF16 rows, even after FP8 dispatch")
        if self.comm is None:
            raise ValueError("MoECommunicatorConfig requires an mscclpp.CommGroup via comm")
        if not isinstance(self.comm, CommGroup):
            raise TypeError("comm must be an mscclpp.CommGroup")
        world_size = self.comm.nranks
        cross_domain = self.comm.nranks_per_ipc_domain != world_size
        max_ranks = 128 if cross_domain else 64
        if not 1 <= world_size <= max_ranks:
            raise ValueError(f"EP requires 1-{max_ranks} ranks")
        if cross_domain and not (latency and layout == DispatchLayout.RANK_MAJOR):
            raise ValueError("EP across multiple CUDA IPC domains requires LATENCY mode with RANK_MAJOR layout")
        if cross_domain:
            domain_size = self.comm.nranks_per_ipc_domain
            if not 0 < domain_size <= 64 or world_size % domain_size or world_size // domain_size > 32:
                raise ValueError("EP across multiple CUDA IPC domains requires 2-32 equal domains of at most 64 ranks")
        if self.num_experts % world_size:
            raise ValueError("num_experts must be divisible by world_size")
        num_local = self.num_experts // world_size
        if not latency and num_local > 128:
            raise ValueError("throughput requires at most 128 experts per rank")
        invalid_id = self.invalid_token_expert_id
        if not latency and invalid_id is not None and invalid_id != -1:
            raise ValueError("invalid_token_expert_id is supported only in LATENCY mode; throughput uses -1")
        if invalid_id is None:
            invalid_id = -1 if self.emit_local_expert_ids or not latency else self.num_experts
        if type(invalid_id) is not int or not -(1 << 31) <= invalid_id < (1 << 31):
            raise ValueError("invalid_token_expert_id must fit in int32")
        if 0 <= invalid_id < self.num_experts:
            raise ValueError("invalid_token_expert_id must not overlap a valid global expert ID")
        validate_quant(self.quant, self.mode, layout, self.hidden_size)
        if torch.version.hip is not None or not torch.cuda.is_available():
            raise RuntimeError("MSCCL++ EP requires CUDA and an SM90 or newer GPU")
        device = self.device
        if device is not None and not isinstance(device, torch.device):
            raise TypeError("device must be a torch.device or None")
        if device is not None and device.type != "cuda":
            raise ValueError("device must be a CUDA device")
        if device is None or device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(device)
        if properties.major < 9:
            raise RuntimeError("MSCCL++ EP requires an SM90 or newer GPU")
        num_sms = properties.multi_processor_count
        blocks = resolve_num_blocks(
            self.num_blocks,
            default=(min(130, num_sms), min(128, num_sms)) if latency else (min(24, num_sms), min(32, num_sms)),
            scalar_combine_offset=-2 if latency else 0,
        )
        min_combine_blocks = (
            world_size if cross_domain else (2 if latency and layout == DispatchLayout.RANK_MAJOR else 1)
        )
        if not (world_size + 2 if latency else 1) <= blocks[0] <= 130 or not min_combine_blocks <= blocks[1] <= 128:
            raise ValueError(
                f"num_blocks must satisfy dispatch <= 130 and {min_combine_blocks} <= combine <= 128; "
                "latency dispatch requires at least world_size + 2 blocks, and all counts must be positive"
            )
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "output_layout", layout)
        object.__setattr__(self, "num_local_experts", num_local)
        object.__setattr__(self, "local_expert_start", self.comm.my_rank * num_local)
        object.__setattr__(self, "invalid_token_expert_id", invalid_id)
        object.__setattr__(self, "num_blocks", blocks)
        object.__setattr__(self, "quant", None if self.quant is None else replace(self.quant))


@dataclass
class DispatchLayoutInfo:
    """GPU-resident per-expert or per-rank counts for dispatched tensors.

    TOKEN_MAJOR outputs are capacity-sized; the native combine operation uses
    private routing metadata and ignores unused tail rows. Its per-expert counts
    count routes and do not define disjoint token ranges.
    RANK_MAJOR uses ``num_tokens_per_rank`` to bound each source rank.
    EXPERT_MAJOR uses ``num_tokens_per_expert`` to bound each local expert.
    Throughput dispatch exposes the caller-provided ``output_count`` from its
    preparation handle in the field matching the layout. Both fields remain
    ``None`` when preparation did not request counts.
    No count is read back to the host.
    """

    kind: DispatchLayout
    num_tokens_per_expert: Optional[torch.Tensor] = None
    num_tokens_per_rank: Optional[torch.Tensor] = None


@dataclass
class DispatchOutputInfo:
    """Layout and quantization metadata shared by an output and its handle."""

    layout: DispatchLayoutInfo
    quant: Optional[QuantConfig] = None


@dataclass
class DispatchOutput:
    """Capacity-sized activations and routing metadata for local expert compute.

    Runtime-owned views retain native storage even after slicing, but their
    contents are reused by later operations. Throughput uses separate dispatch
    and BF16 combine buffers, including when dispatch emits FP8. Latency
    RANK_MAJOR independently configures dispatch and combine formats. Except for
    latency EXPERT_MAJOR, write expert results into ``combine_input_buffer``.
    """

    tokens: torch.Tensor
    quant: Optional[QuantConfig]
    layout: DispatchLayoutInfo
    topk_ids: Optional[torch.Tensor] = None
    weights: Optional[torch.Tensor] = None
    combine_input_buffer: Optional[torch.Tensor] = None


@dataclass(frozen=True, eq=False)
class PrepareHandle:
    """Opaque reusable throughput routing from ``communicator.prepare``.

    Keep routing IDs unchanged until all dispatches using this preparation have
    finished. A new preparation (including automatic preparation by dispatch)
    invalidates this handle. The native runtime validates freshness and matching
    routing pointer, token count, active capacity, and dispatch block count.
    Retains optional output counts, which dispatch exposes without copying.
    """

    _native: _cpp.PrepareHandle = field(repr=False)
    _runtime: _cpp.MoERuntime = field(repr=False)
    _topk_ids: torch.Tensor = field(repr=False)
    _stream: torch.cuda.Stream = field(repr=False)
    _output_count: Optional[torch.Tensor] = field(default=None, repr=False)


@dataclass(frozen=True, eq=False)
class DispatchHandle:
    """Opaque dispatch state consumed by ``communicator.combine``.

    Retains the native runtime and all tensors borrowed by the operation through
    combine. A successful later dispatch or preparation invalidates this handle.
    Host freshness checks run when combine is called or captured, not on replay.
    Retention is not synchronization: finish local and peer GPU use before
    releasing the last runtime/handle/view, including CUDA graph replays.
    """

    output_info: DispatchOutputInfo
    _native: _cpp.DispatchHandle = field(repr=False)
    _runtime: _cpp.MoERuntime = field(repr=False)
    _num_tokens: int = field(repr=False)
    _active_capacity: int = field(repr=False)
    _tensors: Tuple[torch.Tensor, ...] = field(repr=False)
    _stream: torch.cuda.Stream = field(repr=False)
