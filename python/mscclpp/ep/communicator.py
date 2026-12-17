# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""PyTorch tensor boundary for the native expert-parallel runtime."""

from __future__ import annotations

import atexit
from typing import Optional, Tuple, Union
import weakref

import torch

from mscclpp import CommGroup
from mscclpp.utils import torch_dtype_to_mscclpp_dtype

from . import _cpp
from ._cpp import CombineMode, DispatchLayout, MoEMode
from .request_builder import RequestBuilder
from .types import (
    DispatchHandle,
    DispatchOutput,
    DispatchOutputInfo,
    MoECommunicatorConfig,
    PrepareHandle,
    QuantConfig,
)
from .utils import (
    dispatch_shape,
    payload_dtype,
    record_stream,
    requires_initialized,
    resolve_dispatch_format,
    tensor_from_pointer,
    verify_active_capacity,
)


_LIVE_COMMUNICATORS: list[weakref.ref[MoECommunicator]] = []


def _prune_live_communicator(
    ref: weakref.ref[MoECommunicator],
    live: list[weakref.ref[MoECommunicator]] = _LIVE_COMMUNICATORS,
) -> None:
    try:
        live.remove(ref)
    except ValueError:
        pass


def _close_live_communicators() -> None:
    """Release native GPU/IPC/MRC resources before Python/CUDA/MPI teardown."""
    for ref in list(reversed(_LIVE_COMMUNICATORS)):
        comm = ref()
        if comm is None:
            _prune_live_communicator(ref)
            continue
        try:
            comm.close(collective=False)
        except Exception:
            pass


atexit.register(_close_live_communicators)


class MoECommunicator:
    """Collective MoE dispatch/combine on caller-owned CUDA streams.

    LATENCY defaults to EXPERT_MAJOR; THROUGHPUT defaults to TOKEN_MAJOR.
    Construction and collective initialization must precede graph capture.
    Operations otherwise initialize lazily. Host calls must be serialized.
    Expert computation and combine must use the stream of their dispatch.
    Later operations may use another stream only if the caller orders them
    after all earlier work, including CUDA graph replays. This interface
    supplies no autograd backward.
    """

    def __init__(self, config: MoECommunicatorConfig) -> None:
        if not isinstance(config, MoECommunicatorConfig):
            raise TypeError("config must be a MoECommunicatorConfig")
        self._config = config
        self._initialized = False
        self._closed = False
        self._live_ref: Optional[weakref.ref[MoECommunicator]] = None
        with torch.cuda.device(self.device):
            self._runtime = _cpp.create_moe_runtime(
                comm=self.comm.communicator,
                mode=self.mode,
                max_tokens_per_rank=self.max_tokens_per_rank,
                hidden=self.hidden_size,
                num_experts=self.num_experts,
                num_topk=self.topk,
                output_layout=self.output_layout,
                combine_mode=self.combine_mode,
                qps_per_peer=self._config.qps_per_peer,
                n_tokens_per_chunk=self._config.n_tokens_per_chunk,
                combine_inter_domain_dtype=torch_dtype_to_mscclpp_dtype(self._config.combine_inter_domain_dtype),
            )
        self._request_builder = RequestBuilder(self._config, self._runtime)
        self._live_ref = weakref.ref(self, _prune_live_communicator)
        _LIVE_COMMUNICATORS.append(self._live_ref)

    def __enter__(self) -> MoECommunicator:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close(collective=(exc_type is None))

    def close(self, collective: bool = True) -> None:
        """Deterministically release native GPU, IPC, RDMA, and MRC resources.

        When ``collective`` is True (default), initialized MRC runtimes perform a
        collective device drain and bootstrap barrier across all ranks. Pass
        ``collective=False`` during exception unwinding or process teardown to
        release local resources without blocking peer ranks.
        """
        if self._closed:
            return
        self._closed = True
        self._initialized = False
        if self._live_ref is not None:
            _prune_live_communicator(self._live_ref)
            self._live_ref = None
        if self._runtime is not None:
            self._runtime.close(collective=collective)

    @property
    def comm(self) -> CommGroup:
        return self._config.comm

    @property
    def rank(self) -> int:
        return self._runtime.rank

    @property
    def world_size(self) -> int:
        return self._runtime.num_ranks

    @property
    def num_ranks_per_ipc_domain(self) -> int:
        return self._runtime.num_ranks_per_ipc_domain

    @property
    def local_rank(self) -> int:
        return self.device.index

    @property
    def device(self) -> torch.device:
        return self._config.device

    @property
    def mode(self) -> MoEMode:
        return self._config.mode

    @property
    def output_layout(self) -> DispatchLayout:
        return self._config.output_layout

    @property
    def num_experts(self) -> int:
        return self._config.num_experts

    @property
    def num_local_experts(self) -> int:
        return self._config.num_local_experts

    @property
    def local_expert_start(self) -> int:
        return self._config.local_expert_start

    @property
    def hidden_size(self) -> int:
        return self._config.hidden_size

    @property
    def topk(self) -> int:
        return self._config.topk

    @property
    def max_tokens_per_rank(self) -> int:
        return self._config.max_tokens_per_rank

    @property
    def num_blocks(self) -> Tuple[int, int]:
        """Resolved total grid sizes for dispatch and combine, respectively."""
        return self._config.num_blocks

    @property
    def combine_mode(self) -> CombineMode:
        return self._config.combine_mode

    @property
    def invalid_token_expert_id(self) -> int:
        return self._config.invalid_token_expert_id

    @property
    def emit_local_expert_ids(self) -> bool:
        return self._config.emit_local_expert_ids

    def is_available(self) -> bool:
        """Return native support for this runtime's mode and topology."""
        return self._runtime.is_available()

    def is_initialized(self) -> bool:
        """Return whether collective resource initialization has completed."""
        return self._initialized

    def initialize(self) -> None:
        """Collectively initialize once, outside capture; later calls are no-ops."""
        if self._closed:
            raise RuntimeError("MoECommunicator has been closed")
        if self._initialized:
            return
        with torch.cuda.device(self.device):
            self._runtime.initialize()
            self._initialized = True

    @requires_initialized
    def get_dispatch_output_buffer(
        self,
        *,
        quant: Optional[QuantConfig] = None,
        runtime_max_tokens_per_rank: Optional[int] = None,
    ) -> torch.Tensor:
        """Return the runtime's dispatch storage with the requested active strides.

        ``quant`` selects the view's format, defaulting to the communicator's
        format. It does not perform quantization. The allocation is reused by
        subsequent operations; a view does not reserve a separate output slot.
        """
        active = verify_active_capacity(runtime_max_tokens_per_rank, self.max_tokens_per_rank)
        data_type, _, _, _, _, _ = resolve_dispatch_format(self._config, quant)
        with torch.cuda.device(self.device):
            return tensor_from_pointer(
                self._runtime.dispatch_output_buffer_ptr(),
                dispatch_shape(self._config, self.world_size, active),
                payload_dtype(data_type),
                self.device,
                self._runtime,
            )[1]

    @requires_initialized
    def prepare(
        self,
        topk_ids: torch.Tensor,
        *,
        stream: Optional[torch.cuda.Stream] = None,
        runtime_max_tokens_per_rank: Optional[int] = None,
        output_count: Optional[torch.Tensor] = None,
    ) -> PrepareHandle:
        """Prepare throughput routing entirely on the GPU, without moving payloads.

        Optional ``output_count`` receives GPU counts with shape
        ``[num_local_experts]`` for TOKEN_MAJOR or ``[world_size]`` for
        RANK_MAJOR. Dispatches using this handle expose the same tensor in
        their corresponding layout count field.
        Reuse the returned handle only with unchanged routing, token count,
        active capacity, and stream. Every rank must make the same reuse choice.
        """
        caller_stream = self._resolve_stream(stream)
        with torch.cuda.stream(caller_stream):
            arguments = self._request_builder.build_prepare(
                topk_ids, caller_stream, runtime_max_tokens_per_rank, output_count
            )
            record_stream((topk_ids, output_count), caller_stream)
            native = self._runtime.prepare(**arguments)
        return PrepareHandle(
            _native=native,
            _runtime=self._runtime,
            _topk_ids=topk_ids,
            _stream=caller_stream,
            _output_count=output_count,
        )

    @requires_initialized
    def dispatch(
        self,
        input: torch.Tensor,
        topk_ids: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        quant: Optional[QuantConfig] = None,
        *,
        output_buffer: Optional[torch.Tensor] = None,
        stream: Optional[torch.cuda.Stream] = None,
        prepare_handle: Optional[PrepareHandle] = None,
        runtime_max_tokens_per_rank: Optional[int] = None,
    ) -> Tuple[DispatchOutput, DispatchHandle]:
        """Dispatch tokens and return capacity-sized GPU data plus a combine handle.

        Input IDs are contiguous CUDA int64 ``[num_tokens, topk]`` containing
        global expert IDs or negative dropped routes. Optional weights are
        CUDA FP32 with the same shape; omitted weights mean one per valid route.
        Routing values are not copied to or inspected on the host.
        Only latency EXPERT_MAJOR accepts an external ``output_buffer``; other
        layouts require the view returned by ``get_dispatch_output_buffer``.
        Inputs must not overlap the output or runtime receive storage written
        by this operation. Aliasing is a caller precondition and is not checked.
        A captured latency dispatch must include its matching expert work and
        combine before another dispatch; one or more complete pairs are
        supported per graph. Expert work and combine must use this stream.
        """
        if prepare_handle is not None:
            if self.mode != MoEMode.THROUGHPUT:
                raise ValueError("prepare_handle is supported only in THROUGHPUT mode")
            self._validate_handle(prepare_handle, PrepareHandle)
        caller_stream = self._resolve_stream(stream)

        with torch.cuda.stream(caller_stream):
            if self.mode == MoEMode.LATENCY:
                request = self._request_builder.build_latency_dispatch(
                    input, topk_ids, weights, quant, output_buffer, caller_stream, runtime_max_tokens_per_rank
                )
                launch = self._runtime.dispatch_latency
            else:
                request = self._request_builder.build_throughput_dispatch(
                    input,
                    topk_ids,
                    weights,
                    quant,
                    output_buffer,
                    caller_stream,
                    prepare_handle,
                    runtime_max_tokens_per_rank,
                )
                launch = self._runtime.dispatch_throughput
            record_stream(request.tensors, caller_stream)
            native = launch(**request.arguments)

        handle = DispatchHandle(
            output_info=DispatchOutputInfo(layout=request.output.layout, quant=request.output.quant),
            _native=native,
            _runtime=self._runtime,
            _num_tokens=request.num_tokens,
            _active_capacity=request.active_capacity,
            _tensors=request.tensors,
            _stream=caller_stream,
        )
        return request.output, handle

    def combine(
        self,
        expert_output: torch.Tensor,
        handle: DispatchHandle,
        *,
        out: Optional[torch.Tensor] = None,
        stream: Optional[torch.cuda.Stream] = None,
        apply_router_weights: Optional[bool] = None,
    ) -> torch.Tensor:
        """Combine expert outputs into BF16 ``[local_num_tokens, hidden_size]``.

        EXPERT_MAJOR and latency RANK_MAJOR DIRECT_SEND apply routing weights
        natively. The latter expects unweighted per-topk rows; other rank/token
        layouts expect already-weighted local expert sums. Non-EXPERT_MAJOR
        inputs must use ``DispatchOutput.combine_input_buffer``.
        Latency RANK_MAJOR input dtype follows ``QuantConfig.combine_format``:
        BF16 by default, or ``FP8_E4M3_STATIC`` with matching static-FP8
        dispatch. Static E4M3 input is dequantized with the combine scale from
        ``QuantConfig.scale``, defaulting to the dispatch scale. Both scales are
        retained by the handle.
        For latency DIRECT_SEND, set ``apply_router_weights=False`` for
        preweighted expert outputs. By default it is enabled only for
        DIRECT_SEND; other modes ignore this option.
        There is no implicit copy from external expert-output tensors.
        The output must not overlap expert inputs or runtime combine storage.
        The caller must ensure these conditions; buffer aliasing is not checked.
        Combine must use the stream of the dispatch that returned ``handle``.
        """
        self._validate_handle(handle, DispatchHandle)
        caller_stream = self._resolve_stream(stream)
        if caller_stream.cuda_stream != handle._stream.cuda_stream:
            raise ValueError("combine must use the CUDA stream of its dispatch")
        with torch.cuda.stream(caller_stream):
            if self.mode == MoEMode.LATENCY:
                request = self._request_builder.build_latency_combine(
                    expert_output, handle, out, caller_stream, apply_router_weights
                )
                launch = self._runtime.combine_latency
            else:
                request = self._request_builder.build_throughput_combine(expert_output, handle, out, caller_stream)
                launch = self._runtime.combine_throughput
            record_stream((*handle._tensors, expert_output, request.output), caller_stream)
            launch(**request.arguments)
        return request.output

    def _resolve_stream(self, stream: Optional[torch.cuda.Stream]) -> torch.cuda.Stream:
        if stream is None:
            stream = torch.cuda.current_stream(self.device)
        if not isinstance(stream, torch.cuda.Stream):
            raise TypeError("stream must be a torch.cuda.Stream or None")
        if stream.device != self.device:
            raise ValueError(f"stream must be on {self.device}, got {stream.device}")
        return stream

    def _validate_handle(self, handle: Union[PrepareHandle, DispatchHandle], expected_type: type) -> None:
        if not isinstance(handle, expected_type):
            raise TypeError(f"handle must be a Python {expected_type.__name__}")
        if handle._runtime is not self._runtime:
            raise ValueError(f"{expected_type.__name__} belongs to another MoECommunicator")
        if isinstance(handle, DispatchHandle) and (
            type(handle._num_tokens) is not int
            or type(handle._active_capacity) is not int
            or not 0 < handle._active_capacity <= self.max_tokens_per_rank
            or not 0 <= handle._num_tokens <= handle._active_capacity
        ):
            raise ValueError(f"{expected_type.__name__} has an invalid token count or capacity")
