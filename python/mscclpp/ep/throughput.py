# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
#
# Portions adapted from DeepEP (https://github.com/deepseek-ai/DeepEP),
# branch ``chhwang/dev-atomic-add-cleanup``. Licensed under the MIT License.
"""Throughput-mode context."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, List, Optional

import torch

from mscclpp.ep._cpp import DispatchDataType, DispatchLayout, MoEMode, create_moe_runtime
from mscclpp.ep.context import Context
from mscclpp.ep.runtime import Runtime, requires_initialized
from mscclpp.ep.types import (
    DispatchHandle,
    DispatchLayoutInfo,
    DispatchOutput,
    DispatchOutputInfo,
    MoECommunicatorConfig,
    QuantConfig,
    _ThroughputCombineContext,
)
from mscclpp.ep.utils import (
    DevicePointerArray,
    current_stream_ptr as _stream_ptr,
    ptr as _ptr,
    resolve_expert_placement,
    resolve_num_blocks,
    tensor_from_pointer,
)


class ThroughputContext(Context):
    """Throughput-mode context."""

    def __init__(
        self,
        config: MoECommunicatorConfig,
    ) -> None:
        comm = config.comm
        if comm is None:
            raise ValueError("mode=THROUGHPUT requires an mscclpp.CommGroup via comm=")
        output_layout = config.output_layout
        if output_layout is None:
            output_layout = DispatchLayout.TOKEN_MAJOR
        dispatch_blocks, combine_blocks = resolve_num_blocks(
            config.num_blocks,
            default=(20, 20),
            scalar_combine_offset=0,
        )
        if dispatch_blocks <= 0:
            raise ValueError("dispatch block count must be positive in throughput mode")
        if combine_blocks <= 0:
            raise ValueError("combine block count must be positive in throughput mode")
        max_hidden_bytes = config.hidden_size * torch.empty((), dtype=torch.bfloat16).element_size()

        self.rank: int = comm.my_rank
        self.group_size: int = comm.nranks
        self.world_size = comm.nranks
        self.comm = comm
        self.local_rank = torch.cuda.current_device()
        self.device = torch.device("cuda", self.local_rank)
        self.initialized = False
        self.mode = MoEMode.THROUGHPUT
        self.output_layout = output_layout
        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size
        self.topk = config.topk
        self.max_tokens_per_rank = config.max_tokens_per_rank
        self.dispatch_blocks = dispatch_blocks
        self.combine_blocks = combine_blocks
        self.max_hidden_bytes = max_hidden_bytes
        self.enable_overlap = config.enable_overlap

        if self.output_layout not in (DispatchLayout.TOKEN_MAJOR, DispatchLayout.RANK_MAJOR):
            raise NotImplementedError("THROUGHPUT mode supports TOKEN_MAJOR or RANK_MAJOR output")
        if config.invalid_token_expert_id is not None:
            raise ValueError("invalid_token_expert_id is only supported in latency mode")
        self.num_local_experts, self.local_expert_start = resolve_expert_placement(
            num_experts=self.num_experts,
            world_size=self.world_size,
            rank=self.rank,
            num_local_experts=config.num_local_experts,
            local_expert_start=config.local_expert_start,
        )
        if config.quant is not None:
            raise NotImplementedError("throughput quantized dispatch (scales) is not implemented yet")

        self.expert_alignment = config.expert_alignment
        self._dispatch_output_owner: Optional[DevicePointerArray] = None
        self._combine_input_owner: Optional[DevicePointerArray] = None
        self._output_topk_ids_owner: Optional[DevicePointerArray] = None
        self._output_topk_weights_owner: Optional[DevicePointerArray] = None
        self.dispatch_output_buffer: Optional[torch.Tensor] = None
        self.combine_input_buffer: Optional[torch.Tensor] = None
        self._output_topk_ids: Optional[torch.Tensor] = None
        self._output_topk_weights: Optional[torch.Tensor] = None


class ThroughputRuntime(Runtime):
    """Throughput-optimized runtime using bounded communication resources."""

    context: ThroughputContext

    def __init__(self, context: ThroughputContext) -> None:
        cpp_runtime = create_moe_runtime(
            context.comm.communicator,
            context.mode,
            max_tokens_per_rank=context.max_tokens_per_rank,
            hidden=context.hidden_size,
            num_experts=context.num_experts,
            num_topk=context.topk,
            output_layout=context.output_layout,
        )
        super().__init__(context, cpp_runtime)

    def initialize(self) -> None:
        super().initialize()
        if self.context.dispatch_output_buffer is None:
            self._bind_buffers()

    def _bind_buffers(self) -> None:
        context = self.context
        if context.dispatch_output_buffer is not None:
            return
        max_rows = context.world_size * context.max_tokens_per_rank
        context._dispatch_output_owner, context.dispatch_output_buffer = tensor_from_pointer(
            self.cpp_runtime.dispatch_output_buffer_ptr(),
            (max_rows, context.hidden_size),
            torch.bfloat16,
            context.device,
            self.cpp_runtime,
        )
        context._combine_input_owner, context.combine_input_buffer = tensor_from_pointer(
            self.cpp_runtime.combine_input_buffer_ptr(),
            (max_rows, context.hidden_size),
            torch.bfloat16,
            context.device,
            self.cpp_runtime,
        )
        context._output_topk_ids_owner, context._output_topk_ids = tensor_from_pointer(
            self.cpp_runtime.output_topk_ids_buffer_ptr(),
            (max_rows, context.topk),
            torch.int32,
            context.device,
            self.cpp_runtime,
        )
        context._output_topk_weights_owner, context._output_topk_weights = tensor_from_pointer(
            self.cpp_runtime.output_topk_weights_buffer_ptr(),
            (max_rows, context.topk),
            torch.float32,
            context.device,
            self.cpp_runtime,
        )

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
        del output_buffer
        if runtime_max_tokens_per_rank is not None:
            raise ValueError("runtime_max_tokens_per_rank is only supported by latency rank-major dispatch")
        stream_scope = torch.cuda.stream(stream) if stream is not None else nullcontext()
        with stream_scope:
            self._validate_dispatch(input, topk_ids, weights, quant)
            implicit_weights = weights is None
            if weights is None:
                weights = torch.ones(topk_ids.shape, dtype=torch.float32, device=topk_ids.device)
            stream_ptr = _stream_ptr()
            num_tokens = int(input.size(0))
            cache = previous_handle._dispatch_cache if previous_handle is not None else None
            if cache is not None and not self._cache_matches(
                cache, input, topk_ids, weights, implicit_weights, stream_ptr
            ):
                cache = None
            if cache is not None:
                prepare_handle = cache["prepare_handle"]
                output_count = cache["output_count"]
            else:
                count_len = (
                    mode_context.world_size
                    if mode_context.output_layout == DispatchLayout.RANK_MAJOR
                    else mode_context.num_local_experts
                )
                output_count = torch.empty((count_len,), dtype=torch.int32, device=input.device)
                prepare_handle = self.cpp_runtime.prepare(
                    _ptr(topk_ids),
                    num_tokens,
                    mode_context.max_tokens_per_rank,
                    mode_context.dispatch_blocks,
                    stream_ptr,
                    _ptr(output_count),
                )
            native_handle = self.cpp_runtime.dispatch_throughput(
                _ptr(input),
                0,
                _ptr(topk_ids),
                _ptr(weights),
                num_tokens,
                mode_context.max_tokens_per_rank,
                DispatchDataType.BF16,
                mode_context.dispatch_blocks,
                stream_ptr,
                prepare_handle,
            )
            assert mode_context.dispatch_output_buffer is not None
            assert mode_context.combine_input_buffer is not None
            assert mode_context._output_topk_ids is not None
            assert mode_context._output_topk_weights is not None
            recv_x = mode_context.dispatch_output_buffer
            recv_topk_idx = mode_context._output_topk_ids
            recv_topk_weights = mode_context._output_topk_weights
            if mode_context.output_layout == DispatchLayout.RANK_MAJOR:
                recv_tokens_per_rank = output_count
                valid_rows = (
                    torch.arange(mode_context.max_tokens_per_rank, device=input.device)[None, :] < output_count[:, None]
                ).reshape(-1, 1)
                masked_ids = torch.where(
                    valid_rows & (recv_topk_idx >= 0), recv_topk_idx, mode_context.num_local_experts
                ).to(torch.int64)
                num_tokens_per_expert = torch.zeros(
                    mode_context.num_local_experts + 1, dtype=torch.int32, device=input.device
                )
                num_tokens_per_expert.scatter_add_(
                    0, masked_ids.reshape(-1), torch.ones(masked_ids.numel(), dtype=torch.int32, device=input.device)
                )
                num_tokens_per_expert = num_tokens_per_expert[: mode_context.num_local_experts]
            else:
                recv_tokens_per_rank = None
                num_tokens_per_expert = output_count

            dispatch_cache = {
                "prepare_handle": prepare_handle,
                "output_count": output_count,
                "context_id": id(mode_context),
                "num_tokens": num_tokens,
                "device": input.device,
                "stream_ptr": stream_ptr,
                "topk_ids_ptr": topk_ids.data_ptr(),
                "topk_ids_version": topk_ids._version,
                "implicit_weights": implicit_weights,
                "weights_ptr": 0 if implicit_weights else weights.data_ptr(),
                "weights_version": 0 if implicit_weights else weights._version,
            }
            combine_context = _ThroughputCombineContext(
                recv_topk_weights=recv_topk_weights,
                num_tokens=num_tokens,
                native_handle=native_handle,
            )
            output_info = DispatchOutputInfo(
                layout=DispatchLayoutInfo(
                    kind=mode_context.output_layout,
                    num_tokens_per_expert=num_tokens_per_expert,
                    num_tokens_per_rank=recv_tokens_per_rank,
                ),
                quant=None,
            )
            dispatch_out = DispatchOutput(
                tokens=recv_x,
                quant=output_info.quant,
                layout=output_info.layout,
                topk_ids=recv_topk_idx,
                weights=recv_topk_weights,
                combine_input_buffer=mode_context.combine_input_buffer,
            )
            handle = DispatchHandle(output_info=output_info, _context=combine_context, _dispatch_cache=dispatch_cache)
            return dispatch_out, handle

    @requires_initialized
    def combine(
        self,
        expert_output: torch.Tensor,
        handle: DispatchHandle,
        *,
        out: Optional[torch.Tensor],
        stream: Optional[torch.cuda.Stream],
        **_kwargs: Any,
    ) -> torch.Tensor:
        mode_context = self.context
        stream_scope = torch.cuda.stream(stream) if stream is not None else nullcontext()
        with stream_scope:
            self._validate_combine(expert_output, handle)
            context = handle._context
            assert isinstance(context, _ThroughputCombineContext) and context.native_handle is not None
            assert mode_context.combine_input_buffer is not None
            if expert_output.data_ptr() != mode_context.combine_input_buffer.data_ptr():
                mode_context.combine_input_buffer[: expert_output.size(0)].copy_(expert_output)
            if out is None:
                out = torch.empty(
                    (context.num_tokens, mode_context.hidden_size),
                    dtype=torch.bfloat16,
                    device=expert_output.device,
                )
            self.cpp_runtime.combine_throughput(
                _ptr(out),
                context.native_handle,
                mode_context.combine_blocks,
                _stream_ptr(),
            )
            return out

    def _cache_matches(self, cache, input, topk_ids, weights, implicit_weights, stream_ptr: int) -> bool:
        mode_context = self.context
        return (
            cache.get("context_id") == id(mode_context)
            and cache.get("num_tokens") == int(input.size(0))
            and cache.get("device") == input.device
            and cache.get("stream_ptr") == stream_ptr
            and cache.get("topk_ids_ptr") == topk_ids.data_ptr()
            and cache.get("topk_ids_version") == topk_ids._version
            and cache.get("implicit_weights") == implicit_weights
            and (implicit_weights or cache.get("weights_ptr") == weights.data_ptr())
            and (implicit_weights or cache.get("weights_version") == weights._version)
        )

    def _validate_dispatch(self, input, topk_ids, weights, quant) -> None:
        mode_context = self.context
        if quant is not None:
            raise NotImplementedError("throughput dispatch does not support quantized input scales yet")
        if input.dim() != 2 or not input.is_contiguous():
            raise ValueError("input must be a contiguous [num_tokens, hidden] tensor")
        if input.device.type != "cuda" or input.dtype != torch.bfloat16:
            raise ValueError("throughput dispatch input must be a CUDA BF16 tensor")
        if input.size(1) != mode_context.hidden_size:
            raise ValueError(f"input hidden size {input.size(1)} != configured {mode_context.hidden_size}")
        if input.size(0) > mode_context.max_tokens_per_rank:
            raise ValueError("input token count exceeds max_tokens_per_rank")
        if topk_ids.dim() != 2 or not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be a contiguous [num_tokens, topk] tensor")
        if topk_ids.device != input.device or topk_ids.dtype != torch.int64:
            raise ValueError("topk_ids must be an int64 CUDA tensor on the same device as input")
        if topk_ids.shape != (input.size(0), mode_context.topk):
            raise ValueError("topk_ids shape must be [input.size(0), topk]")
        if weights is not None:
            if weights.dim() != 2 or not weights.is_contiguous():
                raise ValueError("weights must be a contiguous [num_tokens, topk] tensor")
            if weights.device != input.device or weights.dtype != torch.float32:
                raise ValueError("weights must be a float32 CUDA tensor on the same device as input")
            if weights.shape != topk_ids.shape:
                raise ValueError("weights shape must match topk_ids")

    def _validate_combine(self, expert_output, handle) -> None:
        mode_context = self.context
        if not isinstance(handle, DispatchHandle) or not isinstance(handle._context, _ThroughputCombineContext):
            raise TypeError("handle must be a DispatchHandle returned by dispatch")
        if expert_output.dim() != 2 or not expert_output.is_contiguous():
            raise ValueError("expert_output must be a contiguous [total_recv_tokens, hidden] tensor")
        if expert_output.size(1) != mode_context.hidden_size:
            raise ValueError(
                f"expert_output hidden size {expert_output.size(1)} != configured {mode_context.hidden_size}"
            )
