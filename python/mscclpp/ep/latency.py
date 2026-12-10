# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Latency-mode context."""

from __future__ import annotations

from typing import Any, Optional

import torch

from mscclpp.ep._cpp import CombineMode, DispatchDataType, DispatchLayout, MoEMode, create_moe_runtime
from mscclpp.ep.context import Context
from mscclpp.ep.runtime import Runtime, requires_initialized
from mscclpp.ep.types import (
    DispatchHandle,
    DispatchLayoutInfo,
    DispatchOutput,
    DispatchOutputInfo,
    MoECommunicatorConfig,
    QuantConfig,
    _ExpertMajorCombineContext,
    _RankMajorCombineContext,
)
from mscclpp.ep.utils import (
    DevicePointerArray,
    build_native_quant_config,
    cuda_stream_ptr,
    dispatch_scale_block_size,
    dispatch_scale_dtype,
    resolve_expert_placement,
    resolve_num_blocks,
    tensor_from_pointer,
    torch_dtype_to_mscclpp,
    unpack_scale,
)


class LatencyContext(Context):
    """Latency-mode context."""

    def __init__(self, config: MoECommunicatorConfig) -> None:
        comm = config.comm
        if comm is None:
            raise ValueError("mode=LATENCY requires an mscclpp.CommGroup via comm=")
        output_layout = config.output_layout
        if output_layout is None:
            output_layout = DispatchLayout.EXPERT_MAJOR

        self.comm = comm
        self.rank = comm.my_rank
        self.world_size = comm.nranks
        self.local_rank = torch.cuda.current_device()
        self.device = torch.device("cuda", self.local_rank)
        num_sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        dispatch_blocks, combine_blocks = resolve_num_blocks(
            config.num_blocks,
            default=(min(130, num_sms), min(128, num_sms)),
            scalar_combine_offset=-2,
        )
        cross_domain = comm.nranks_per_ipc_domain < comm.nranks

        self.initialized = False
        self.mode = MoEMode.LATENCY
        self.output_layout = output_layout

        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size
        self.topk = config.topk
        self.max_tokens_per_rank = config.max_tokens_per_rank
        self.dispatch_blocks = dispatch_blocks
        self.combine_blocks = combine_blocks
        self.combine_mode = config.combine_mode
        self.emit_local_expert_ids = config.emit_local_expert_ids
        self.qps_per_peer = config.qps_per_peer
        self.n_tokens_per_chunk = config.n_tokens_per_chunk
        self.combine_inter_domain_dtype = config.combine_inter_domain_dtype
        if type(self.emit_local_expert_ids) is not bool:
            raise TypeError("emit_local_expert_ids must be a bool")
        default_invalid_id = -1 if self.emit_local_expert_ids else self.num_experts
        self.invalid_token_expert_id = (
            default_invalid_id if config.invalid_token_expert_id is None else config.invalid_token_expert_id
        )
        self.enable_overlap = config.enable_overlap

        if self.output_layout not in (
            DispatchLayout.EXPERT_MAJOR,
            DispatchLayout.RANK_MAJOR,
        ):
            raise NotImplementedError("unsupported latency output layout")
        if cross_domain and self.output_layout != DispatchLayout.RANK_MAJOR:
            raise ValueError("EP across multiple CUDA IPC domains requires LATENCY mode with RANK_MAJOR layout")
        if cross_domain:
            domain_size = comm.nranks_per_ipc_domain
            if not 0 < domain_size <= 64 or self.world_size % domain_size or self.world_size // domain_size > 32:
                raise ValueError("EP across multiple CUDA IPC domains requires 2-32 equal domains of at most 64 ranks")
        if self.emit_local_expert_ids and self.output_layout != DispatchLayout.RANK_MAJOR:
            raise ValueError("emit_local_expert_ids requires latency RANK_MAJOR dispatch")
        if type(self.qps_per_peer) is not int or not 1 <= self.qps_per_peer <= 4:
            raise ValueError("qps_per_peer must be in [1, 4]")
        if type(self.n_tokens_per_chunk) is not int or not 1 <= self.n_tokens_per_chunk <= 128:
            raise ValueError("n_tokens_per_chunk must be in [1, 128]")
        torch_dtype_to_mscclpp(self.combine_inter_domain_dtype)
        max_ranks = 128 if cross_domain else 64
        if not 1 <= self.world_size <= max_ranks:
            raise ValueError(f"EP requires 1-{max_ranks} ranks")
        if self.num_experts % self.world_size != 0:
            raise ValueError("latency mode requires num_experts divisible by world_size")
        if not self.world_size + 2 <= dispatch_blocks <= 130:
            raise ValueError("dispatch block count must be between world_size + 2 and 130 in latency mode")
        min_combine_blocks = (
            self.world_size if cross_domain else (2 if self.output_layout == DispatchLayout.RANK_MAJOR else 1)
        )
        if not min_combine_blocks <= combine_blocks <= 128:
            raise ValueError(f"combine block count must be between {min_combine_blocks} and 128 in latency mode")
        if not isinstance(self.combine_mode, CombineMode):
            raise TypeError("combine_mode must be a CombineMode")
        if type(self.invalid_token_expert_id) is not int:
            raise TypeError("invalid_token_expert_id must be an int or None")
        if not -(1 << 31) <= self.invalid_token_expert_id < (1 << 31):
            raise ValueError("invalid_token_expert_id must fit in int32")
        if 0 <= self.invalid_token_expert_id < self.num_experts:
            raise ValueError("invalid_token_expert_id must not overlap a valid global expert ID")
        if self.output_layout == DispatchLayout.RANK_MAJOR:
            if self.combine_mode not in (
                CombineMode.RANK_LOCAL_REDUCE,
                CombineMode.DIRECT_SEND,
            ):
                raise ValueError("RANK_MAJOR output requires a supported combine mode")
            if self.enable_overlap:
                raise NotImplementedError("RANK_MAJOR output does not support overlapping calls yet")

        self.num_local_experts, self.local_expert_start = resolve_expert_placement(
            num_experts=self.num_experts,
            world_size=self.world_size,
            rank=self.rank,
            num_local_experts=config.num_local_experts,
            local_expert_start=config.local_expert_start,
        )

        self.quant = config.quant
        self.native_quant = build_native_quant_config(config.quant)
        self.dispatch_data_type = self.native_quant.dispatch_data_type
        self.combine_data_type = self.native_quant.combine_data_type
        if self.output_layout == DispatchLayout.RANK_MAJOR:
            if self.dispatch_data_type == DispatchDataType.FP8_E4M3:
                raise ValueError("block-scaled FP8 is unsupported for RANK_MAJOR; use FP8_E4M3_STATIC or MXFP8_E4M3")
            if self.dispatch_data_type == DispatchDataType.MXFP8_E4M3 and self.hidden_size % 32 != 0:
                raise ValueError("MXFP8_E4M3 requires hidden_size divisible by 32")
        elif self.dispatch_data_type not in (DispatchDataType.BF16, DispatchDataType.FP8_E4M3):
            raise ValueError(f"{self.dispatch_data_type} is supported only by latency RANK_MAJOR dispatch")

        self._dispatch_scales: Optional[torch.Tensor] = None
        self._dispatch_src_info: Optional[torch.Tensor] = None
        self._dispatch_topk_ids: Optional[torch.Tensor] = None
        self._dispatch_weights: Optional[torch.Tensor] = None
        self._dispatch_layout_range: Optional[torch.Tensor] = None
        self._dispatch_count: Optional[torch.Tensor] = None

        self._dispatch_output_owner: Optional[DevicePointerArray] = None
        self._combine_input_owner: Optional[DevicePointerArray] = None
        self._output_topk_ids_owner: Optional[DevicePointerArray] = None
        self._output_topk_weights_owner: Optional[DevicePointerArray] = None
        self._output_scales_owner: Optional[DevicePointerArray] = None
        self._output_topk_ids: Optional[torch.Tensor] = None
        self._output_topk_weights: Optional[torch.Tensor] = None
        self._output_scales: Optional[torch.Tensor] = None
        self.dispatch_output_buffer: Optional[torch.Tensor] = None
        self.combine_input_buffer: Optional[torch.Tensor] = None


class LatencyRuntime(Runtime):
    """Latency-optimized runtime."""

    context: LatencyContext

    def __init__(self, context: LatencyContext) -> None:
        cpp_runtime = create_moe_runtime(
            context.comm.communicator,
            context.mode,
            max_tokens_per_rank=context.max_tokens_per_rank,
            hidden=context.hidden_size,
            num_experts=context.num_experts,
            num_topk=context.topk,
            output_layout=context.output_layout,
            combine_mode=context.combine_mode,
            qps_per_peer=context.qps_per_peer,
            n_tokens_per_chunk=context.n_tokens_per_chunk,
            combine_inter_domain_dtype=torch_dtype_to_mscclpp(context.combine_inter_domain_dtype),
        )
        super().__init__(context, cpp_runtime)

    @requires_initialized
    def get_dispatch_output_buffer(self) -> torch.Tensor:
        """Return the stable runtime-owned dispatch output buffer."""
        if self.context.dispatch_output_buffer is None:
            raise RuntimeError("latency dispatch output buffer is unavailable")
        return self.context.dispatch_output_buffer

    @requires_initialized
    def dispatch(
        self,
        input: torch.Tensor,
        topk_ids: torch.Tensor,
        weights: Optional[torch.Tensor],
        quant: Optional[QuantConfig],
        *,
        output_buffer: Optional[torch.Tensor],
        stream: Optional[torch.cuda.Stream],
        previous_handle: Optional[DispatchHandle],
        runtime_max_tokens_per_rank: Optional[int],
    ) -> tuple[DispatchOutput, DispatchHandle]:
        mode_context = self.context
        del previous_handle
        active_capacity = self._resolve_capacity(runtime_max_tokens_per_rank)
        if output_buffer is None:
            assert mode_context.dispatch_output_buffer is not None
            output_buffer = mode_context.dispatch_output_buffer
        self._validate_dispatch(input, topk_ids, weights, quant, output_buffer, active_capacity)

        out_buf, scales, src_info, recv_topk_ids, recv_weights, layout_range, count = self._dispatch_outputs(
            output_buffer
        )
        native_handle = self.cpp_runtime.dispatch_latency(
            input.data_ptr(),
            topk_ids.data_ptr(),
            0 if weights is None else weights.data_ptr(),
            out_buf.data_ptr(),
            0 if scales is None else scales.data_ptr(),
            0 if src_info is None else src_info.data_ptr(),
            0 if recv_topk_ids is None else recv_topk_ids.data_ptr(),
            0 if recv_weights is None else recv_weights.data_ptr(),
            0 if layout_range is None else layout_range.data_ptr(),
            count.data_ptr(),
            input.size(0),
            active_capacity,
            mode_context.invalid_token_expert_id,
            mode_context.native_quant,
            mode_context.dispatch_blocks,
            cuda_stream_ptr(stream),
            mode_context.emit_local_expert_ids,
        )
        active_rows = mode_context.world_size * active_capacity
        if (
            mode_context.output_layout == DispatchLayout.RANK_MAJOR
            and active_capacity < mode_context.max_tokens_per_rank
        ):
            out_buf = out_buf[:active_rows]
            if recv_topk_ids is not None:
                recv_topk_ids = recv_topk_ids[:active_rows]
            if recv_weights is not None:
                recv_weights = recv_weights[:active_rows]
            if scales is not None:
                scales = scales[:active_rows]
        if mode_context.dispatch_data_type == DispatchDataType.BF16:
            output_quant = None
        elif mode_context.dispatch_data_type == DispatchDataType.FP8_E4M3_STATIC:
            d_scale, c_scale = unpack_scale(mode_context.quant.scale if mode_context.quant is not None else None)
            resolved_scale: Any = (
                (d_scale, d_scale if c_scale is None else c_scale)
                if mode_context.combine_data_type == DispatchDataType.FP8_E4M3_STATIC
                else d_scale
            )
            output_quant = QuantConfig(
                format=mode_context.dispatch_data_type,
                scale=resolved_scale,
                input_mode=mode_context.native_quant.input_mode,
                combine_format=mode_context.combine_data_type,
            )
        else:
            output_quant = QuantConfig(
                format=mode_context.dispatch_data_type,
                block_scales=scales,
            )
        if mode_context.output_layout == DispatchLayout.EXPERT_MAJOR:
            layout_info = DispatchLayoutInfo(kind=mode_context.output_layout, num_tokens_per_expert=count)
        elif mode_context.output_layout == DispatchLayout.RANK_MAJOR:
            layout_info = DispatchLayoutInfo(
                kind=mode_context.output_layout,
                num_tokens_per_rank=count,
            )
        else:
            raise ValueError(f"unsupported latency output layout: {mode_context.output_layout}")
        output_info = DispatchOutputInfo(layout=layout_info, quant=output_quant)
        combine_input_buffer = mode_context.combine_input_buffer
        if mode_context.output_layout == DispatchLayout.RANK_MAJOR:
            assert combine_input_buffer is not None
        dispatch_out = DispatchOutput(
            tokens=out_buf,
            quant=output_info.quant,
            layout=output_info.layout,
            topk_ids=recv_topk_ids,
            weights=recv_weights,
            combine_input_buffer=(
                combine_input_buffer[:active_rows] if mode_context.output_layout == DispatchLayout.RANK_MAJOR else None
            ),
        )
        if mode_context.output_layout == DispatchLayout.EXPERT_MAJOR:
            assert layout_range is not None
            assert src_info is not None
            handle = DispatchHandle(
                output_info=output_info,
                _context=_ExpertMajorCombineContext(
                    topk_ids=topk_ids,
                    weights=weights,
                    num_experts=mode_context.num_experts,
                    num_tokens=input.size(0),
                    hidden_size=mode_context.hidden_size,
                    src_info=src_info,
                    layout_range=layout_range,
                    native_handle=native_handle,
                ),
            )
        elif mode_context.output_layout == DispatchLayout.RANK_MAJOR:
            handle = DispatchHandle(
                output_info=output_info,
                _context=_RankMajorCombineContext(
                    topk_ids=topk_ids,
                    weights=weights,
                    num_experts=mode_context.num_experts,
                    num_tokens=input.size(0),
                    hidden_size=mode_context.hidden_size,
                    max_tokens_per_rank=active_capacity,
                    native_handle=native_handle,
                ),
            )
        else:
            raise ValueError(f"unsupported latency output layout: {mode_context.output_layout}")
        return dispatch_out, handle

    @requires_initialized
    def combine(
        self,
        expert_output: torch.Tensor,
        handle: DispatchHandle,
        *,
        out: Optional[torch.Tensor],
        stream: Optional[torch.cuda.Stream],
        **kwargs: Any,
    ) -> torch.Tensor:
        mode_context = self.context
        self._validate_combine(expert_output, handle, out)
        context = handle._context
        apply_router_weights = kwargs.pop("apply_router_weights", mode_context.combine_mode == CombineMode.DIRECT_SEND)
        if (
            not isinstance(context, (_ExpertMajorCombineContext, _RankMajorCombineContext))
            or context.native_handle is None
        ):
            raise ValueError("DispatchHandle does not contain latency combine context")
        if out is None:
            out = torch.empty(
                (context.num_tokens, mode_context.hidden_size),
                dtype=torch.bfloat16,
                device=expert_output.device,
            )
        combine_ptr = expert_output.data_ptr()
        if (
            mode_context.output_layout == DispatchLayout.RANK_MAJOR
            and mode_context.combine_input_buffer is not None
            and combine_ptr != mode_context.combine_input_buffer.data_ptr()
        ):
            target = mode_context.combine_input_buffer[: expert_output.size(0)]
            if stream is not None:
                with torch.cuda.stream(stream):
                    target.copy_(expert_output)
            else:
                target.copy_(expert_output)
            combine_ptr = target.data_ptr()
        self.cpp_runtime.combine_latency(
            combine_ptr,
            out.data_ptr(),
            context.native_handle,
            mode_context.combine_blocks,
            cuda_stream_ptr(stream),
            bool(apply_router_weights),
        )
        return out

    def initialize(self) -> None:
        """Collectively initialize and bind latency communication resources."""
        super().initialize()
        if self.context.dispatch_output_buffer is None:
            self._bind_buffers()

    def _bind_buffers(self) -> None:
        """Create tensor views over runtime-owned latency buffers."""
        context = self.context
        if context.dispatch_output_buffer is not None:
            return
        if context.output_layout == DispatchLayout.EXPERT_MAJOR:
            dispatch_shape = (
                context.num_local_experts,
                context.world_size * context.max_tokens_per_rank,
                context.hidden_size,
            )
        else:
            dispatch_shape = (context.world_size * context.max_tokens_per_rank, context.hidden_size)

        dispatch_dtype = torch.bfloat16 if context.dispatch_data_type == DispatchDataType.BF16 else torch.float8_e4m3fn
        context._dispatch_output_owner, context.dispatch_output_buffer = tensor_from_pointer(
            self.cpp_runtime.dispatch_output_buffer_ptr(),
            dispatch_shape,
            dispatch_dtype,
            context.device,
            self.cpp_runtime,
        )

        if context.output_layout != DispatchLayout.RANK_MAJOR:
            return

        metadata_shape = (context.world_size * context.max_tokens_per_rank, context.topk)
        context._output_topk_ids_owner, context._output_topk_ids = tensor_from_pointer(
            self.cpp_runtime.output_topk_ids_buffer_ptr(),
            metadata_shape,
            torch.int32,
            context.device,
            self.cpp_runtime,
        )
        context._output_topk_weights_owner, context._output_topk_weights = tensor_from_pointer(
            self.cpp_runtime.output_topk_weights_buffer_ptr(),
            metadata_shape,
            torch.float32,
            context.device,
            self.cpp_runtime,
        )
        if context.dispatch_data_type == DispatchDataType.MXFP8_E4M3:
            context._output_scales_owner, context._output_scales = tensor_from_pointer(
                self.cpp_runtime.output_scales_buffer_ptr(),
                (context.world_size * context.max_tokens_per_rank, context.hidden_size // 32),
                torch.uint8,
                context.device,
                self.cpp_runtime,
            )
        combine_dtype = (
            torch.float8_e4m3fn if context.combine_data_type == DispatchDataType.FP8_E4M3_STATIC else torch.bfloat16
        )
        combine_shape = (
            (context.world_size * context.max_tokens_per_rank, context.topk, context.hidden_size)
            if context.combine_mode == CombineMode.DIRECT_SEND
            else (context.world_size * context.max_tokens_per_rank, context.hidden_size)
        )
        context._combine_input_owner, context.combine_input_buffer = tensor_from_pointer(
            self.cpp_runtime.combine_input_buffer_ptr(),
            combine_shape,
            combine_dtype,
            context.device,
            self.cpp_runtime,
        )

    def _resolve_capacity(self, runtime_max_tokens_per_rank: Optional[int]) -> int:
        mode_context = self.context
        resolved = (
            mode_context.max_tokens_per_rank if runtime_max_tokens_per_rank is None else runtime_max_tokens_per_rank
        )
        if type(resolved) is not int or not 0 < resolved <= mode_context.max_tokens_per_rank:
            raise ValueError("runtime_max_tokens_per_rank must be positive and not exceed max_tokens_per_rank")
        if mode_context.output_layout != DispatchLayout.RANK_MAJOR and resolved != mode_context.max_tokens_per_rank:
            raise ValueError("runtime_max_tokens_per_rank is only supported by rank-major dispatch")
        return resolved

    def _dispatch_outputs(self, output_buffer: torch.Tensor):
        mode_context = self.context
        device = output_buffer.device
        slots_per_expert = mode_context.world_size * mode_context.max_tokens_per_rank
        if mode_context._dispatch_count is None or mode_context._dispatch_count.device != device:
            mode_context._dispatch_scales = None
            mode_context._dispatch_topk_ids = None
            mode_context._dispatch_weights = None
            if mode_context.output_layout == DispatchLayout.EXPERT_MAJOR:
                mode_context._dispatch_src_info = torch.empty(
                    (mode_context.num_local_experts, slots_per_expert),
                    dtype=torch.int32,
                    device=device,
                )
                mode_context._dispatch_layout_range = torch.empty(
                    (mode_context.num_local_experts, mode_context.world_size),
                    dtype=torch.int64,
                    device=device,
                )
                mode_context._dispatch_count = torch.empty(
                    (mode_context.num_local_experts,), dtype=torch.int32, device=device
                )
                scale_block_size = dispatch_scale_block_size(mode_context.dispatch_data_type)
                if scale_block_size:
                    num_scales = mode_context.hidden_size // scale_block_size
                    scale_storage = torch.empty(
                        (mode_context.num_local_experts, num_scales, slots_per_expert),
                        dtype=dispatch_scale_dtype(mode_context.dispatch_data_type),
                        device=device,
                    )
                    mode_context._dispatch_scales = scale_storage.transpose(1, 2)
            elif mode_context.output_layout == DispatchLayout.RANK_MAJOR:
                mode_context._dispatch_src_info = None
                assert mode_context._output_topk_ids is not None
                assert mode_context._output_topk_weights is not None
                mode_context._dispatch_scales = mode_context._output_scales
                mode_context._dispatch_topk_ids = mode_context._output_topk_ids
                mode_context._dispatch_weights = mode_context._output_topk_weights
                mode_context._dispatch_layout_range = None
                mode_context._dispatch_count = torch.empty((mode_context.world_size,), dtype=torch.int32, device=device)
            else:
                raise ValueError(f"unsupported latency output layout: {mode_context.output_layout}")
        assert mode_context._dispatch_count is not None
        return (
            output_buffer,
            mode_context._dispatch_scales,
            mode_context._dispatch_src_info,
            mode_context._dispatch_topk_ids,
            mode_context._dispatch_weights,
            mode_context._dispatch_layout_range,
            mode_context._dispatch_count,
        )

    def _validate_dispatch(self, input, topk_ids, weights, quant, output_buffer, active_capacity: int) -> None:
        mode_context = self.context
        if quant is not None:
            raise NotImplementedError(
                "per-call input quant metadata is not supported; configure dispatch output quantization on the communicator"
            )
        if input.dim() != 2 or not input.is_contiguous():
            raise ValueError("input must be a contiguous [num_tokens, hidden_size] tensor")
        expected_input_dtype = (
            torch.float8_e4m3fn
            if (
                mode_context.dispatch_data_type == DispatchDataType.FP8_E4M3_STATIC
                and mode_context.native_quant.input_mode == QuantConfig.InputMode.PREQUANTIZED
            )
            else torch.bfloat16
        )
        if input.device.type != "cuda" or input.dtype != expected_input_dtype:
            raise ValueError(f"latency dispatch input must be a CUDA {expected_input_dtype} tensor")
        if input.size(1) != mode_context.hidden_size:
            raise ValueError(f"input hidden size {input.size(1)} does not match configured {mode_context.hidden_size}")
        if input.size(0) > active_capacity:
            raise ValueError("input token count exceeds runtime_max_tokens_per_rank")
        if topk_ids.dim() != 2 or not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be a contiguous [num_tokens, topk] tensor")
        if topk_ids.device != input.device or topk_ids.dtype != torch.int64:
            raise ValueError("topk_ids must be an int64 CUDA tensor on the same device as input")
        if topk_ids.shape != (input.size(0), mode_context.topk):
            raise ValueError("topk_ids shape must match [input.size(0), configured topk]")
        if weights is not None:
            if weights.dim() != 2 or not weights.is_contiguous():
                raise ValueError("weights must be a contiguous [num_tokens, topk] tensor")
            if weights.device != input.device or weights.dtype != torch.float32:
                raise ValueError("weights must be a float32 CUDA tensor on the same device as input")
            if weights.shape != topk_ids.shape:
                raise ValueError("weights shape must match topk_ids")
        slots_per_expert = mode_context.world_size * mode_context.max_tokens_per_rank
        if mode_context.output_layout == DispatchLayout.EXPERT_MAJOR:
            expected_shape = (
                mode_context.num_local_experts,
                slots_per_expert,
                mode_context.hidden_size,
            )
        elif mode_context.output_layout == DispatchLayout.RANK_MAJOR:
            expected_shape = (
                mode_context.world_size * mode_context.max_tokens_per_rank,
                mode_context.hidden_size,
            )
        else:
            raise ValueError(f"unsupported latency output layout: {mode_context.output_layout}")
        if mode_context.output_layout == DispatchLayout.RANK_MAJOR:
            assert mode_context.dispatch_output_buffer is not None
            if output_buffer.data_ptr() != mode_context.dispatch_output_buffer.data_ptr():
                raise ValueError("RANK_MAJOR output uses the runtime-owned dispatch output buffer")
            return
        if output_buffer.dim() != len(expected_shape) or not output_buffer.is_contiguous():
            raise ValueError(f"output_buffer must be a contiguous {mode_context.output_layout} tensor")
        expected_dtype = (
            torch.bfloat16 if mode_context.dispatch_data_type == DispatchDataType.BF16 else torch.float8_e4m3fn
        )
        if output_buffer.device != input.device or output_buffer.dtype != expected_dtype:
            raise ValueError(f"output_buffer must be a {expected_dtype} CUDA tensor on the same device as input")
        if tuple(output_buffer.shape) != expected_shape:
            raise ValueError(f"output_buffer shape must be {expected_shape}")

    def _validate_combine(self, expert_output, handle, out) -> None:
        mode_context = self.context
        if not isinstance(handle, DispatchHandle) or not isinstance(
            handle._context, (_ExpertMajorCombineContext, _RankMajorCombineContext)
        ):
            raise ValueError("DispatchHandle does not contain latency combine context")
        context = handle._context
        if context.num_experts != mode_context.num_experts or context.hidden_size != mode_context.hidden_size:
            raise ValueError("DispatchHandle does not belong to this MoECommunicator configuration")
        if handle.output_info.layout.kind != mode_context.output_layout:
            raise ValueError("DispatchHandle output layout does not match this MoECommunicator")
        output_quant = handle.output_info.quant
        handle_data_type = DispatchDataType.BF16 if output_quant is None else output_quant.format
        if handle_data_type != mode_context.dispatch_data_type:
            raise ValueError("DispatchHandle quantization does not match this MoECommunicator configuration")
        active_capacity = (
            context.max_tokens_per_rank
            if isinstance(context, _RankMajorCombineContext)
            else mode_context.max_tokens_per_rank
        )
        slots_per_expert = mode_context.world_size * active_capacity
        if handle.output_info.layout.kind == DispatchLayout.EXPERT_MAJOR:
            expected_shape = (
                mode_context.num_local_experts,
                slots_per_expert,
                mode_context.hidden_size,
            )
        elif (
            handle.output_info.layout.kind == DispatchLayout.RANK_MAJOR
            and mode_context.combine_mode == CombineMode.DIRECT_SEND
        ):
            expected_shape = (
                mode_context.world_size * active_capacity,
                mode_context.topk,
                mode_context.hidden_size,
            )
        elif handle.output_info.layout.kind == DispatchLayout.RANK_MAJOR:
            expected_shape = (
                mode_context.world_size * active_capacity,
                mode_context.hidden_size,
            )
        else:
            raise ValueError(f"unsupported latency output layout: {handle.output_info.layout.kind}")
        if expert_output.dim() != len(expected_shape) or not expert_output.is_contiguous():
            raise ValueError("expert_output must keep dispatch output's contiguous layout")
        if tuple(expert_output.shape) != expected_shape:
            raise ValueError(f"expert_output shape must be {expected_shape}")
        expected_combine_dtype = (
            torch.float8_e4m3fn
            if mode_context.combine_data_type == DispatchDataType.FP8_E4M3_STATIC
            else torch.bfloat16
        )
        if expert_output.dtype != expected_combine_dtype:
            raise ValueError(f"expert_output must be {expected_combine_dtype}")
        if handle.output_info.layout.kind == DispatchLayout.RANK_MAJOR:
            assert mode_context.combine_input_buffer is not None
            valid_ptrs = {mode_context.combine_input_buffer.data_ptr()}
            if (
                mode_context.combine_mode == CombineMode.RANK_LOCAL_REDUCE
                and mode_context.dispatch_data_type == DispatchDataType.BF16
                and mode_context.dispatch_output_buffer is not None
            ):
                valid_ptrs.add(mode_context.dispatch_output_buffer.data_ptr())
            if expert_output.data_ptr() not in valid_ptrs:
                raise ValueError("RANK_MAJOR combine requires the runtime-owned combine input buffer")
        if out is not None:
            expected_out_shape = (context.num_tokens, mode_context.hidden_size)
            if tuple(out.shape) != expected_out_shape or out.dtype != torch.bfloat16 or not out.is_contiguous():
                raise ValueError(f"out must be a contiguous BF16 tensor with shape {expected_out_shape}")
