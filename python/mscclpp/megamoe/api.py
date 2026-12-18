# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Torch tensor adapter for the pointer-only native MegaMoE binding."""

from dataclasses import dataclass, fields
import math

from .expert_slot import Replica


def is_available() -> bool:
    """Whether this MSCCL++ build includes MegaMoE (not a hardware capability test)."""
    from mscclpp import _mscclpp

    return bool(getattr(_mscclpp, "megamoe_available", lambda: False)())


@dataclass(frozen=True)
class MegaMoEConfig:
    """Immutable dimensions for a collectively constructed routed-expert context.

    ``intermediate`` is the post-SwiGLU width. Experts are assigned in contiguous
    ``num_experts // world_size`` blocks. ``sm_margin`` reserves SMs, not a fraction:
    32 on a 152-SM GB200 permits at most 120 persistent CTAs.
    """

    rank: int
    world_size: int
    max_tokens: int
    hidden: int
    intermediate: int
    num_experts: int
    top_k: int
    sm_margin: int = 0
    gate_up_clamp: float = -1.0
    weight_dtype: str = "mxfp4"
    activation_dtype: str = "mxfp8"
    activation_scale: float | None = None
    combine_route_weights: bool = False
    compute_only: bool = False
    swiglu_bf16_round: bool = False
    mxfp8_quant_fast_math: bool = False

    def __post_init__(self):
        for name in (
            "rank",
            "world_size",
            "max_tokens",
            "hidden",
            "intermediate",
            "num_experts",
            "top_k",
            "sm_margin",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 2**31 - 1:
                raise ValueError(f"{name} must be a nonnegative 32-bit integer")
        if not 1 <= self.world_size <= 72 or not self.rank < self.world_size:
            raise ValueError("world_size must be in [1, 72] and rank in [0, world_size)")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if any(value < 128 or value % 128 or value > (2**31 - 1) // 2 for value in (self.hidden, self.intermediate)):
            raise ValueError("hidden and intermediate must be multiples of 128 within signed 32-bit indexing")
        if self.num_experts < 1 or self.num_experts % self.world_size:
            raise ValueError("num_experts must be positive and divisible by world_size")
        if not 1 <= self.top_k <= min(32, self.num_experts):
            raise ValueError("top_k must be in [1, min(32, num_experts)]")
        if self.world_size * self.max_tokens * self.top_k > 2**31 - 1:
            raise ValueError("routing capacity exceeds signed 32-bit indexing")
        if not isinstance(self.gate_up_clamp, (int, float)) or not math.isfinite(self.gate_up_clamp):
            raise ValueError("gate_up_clamp must be finite; negative disables clamping")
        if not isinstance(self.combine_route_weights, bool):
            raise ValueError("combine_route_weights must be a bool")
        if not isinstance(self.compute_only, bool):
            raise ValueError("compute_only must be a bool")
        if not isinstance(self.swiglu_bf16_round, bool):
            raise ValueError("swiglu_bf16_round must be a bool")
        if not isinstance(self.mxfp8_quant_fast_math, bool):
            raise ValueError("mxfp8_quant_fast_math must be a bool")
        if not isinstance(self.weight_dtype, str) or self.weight_dtype not in ("mxfp4", "mxfp8"):
            raise ValueError("weight_dtype must be 'mxfp4' or 'mxfp8'")
        if not isinstance(self.activation_dtype, str) or self.activation_dtype not in (
            "mxfp8",
            "fp8_static",
            "bf16",
        ):
            raise ValueError("activation_dtype must be 'mxfp8', 'fp8_static', or 'bf16'")
        if self.weight_dtype == "mxfp8" and self.activation_dtype == "mxfp8" and self.activation_scale is None:
            object.__setattr__(self, "activation_dtype", "bf16")
        elif self.activation_dtype == "bf16" and self.weight_dtype == "mxfp4":
            object.__setattr__(self, "weight_dtype", "mxfp8")
        if self.weight_dtype == "mxfp8":
            if self.activation_dtype != "bf16" or self.activation_scale is not None:
                raise ValueError("weight_dtype='mxfp8' requires activation_dtype='bf16' without activation_scale")
        elif (self.world_size, self.num_experts, self.top_k) == (1, 1, 1):
            raise ValueError("MXFP4/MXFP8 currently supports routed experts only")
        if self.activation_scale is not None:
            if (
                isinstance(self.activation_scale, bool)
                or not isinstance(self.activation_scale, (int, float))
                or not math.isfinite(self.activation_scale)
                or self.activation_scale <= 0
            ):
                raise ValueError("activation_scale must be a finite positive float")
            object.__setattr__(self, "activation_scale", float(self.activation_scale))
            if self.activation_dtype == "mxfp8":
                object.__setattr__(self, "activation_dtype", "fp8_static")
        elif self.activation_dtype == "fp8_static":
            object.__setattr__(self, "activation_scale", 1.0)
        if self.mxfp8_quant_fast_math and self.activation_dtype != "mxfp8":
            raise ValueError("mxfp8_quant_fast_math requires activation_dtype='mxfp8'")

    @property
    def is_w8a16(self) -> bool:
        """Whether weights use MXFP8 (E4M3 + E8M0 K32) and activations use BF16."""
        return self.weight_dtype == "mxfp8"

    @property
    def is_static_fp8(self) -> bool:
        """Whether activations and combine use FP8 E4M3 with per-tensor static scales."""
        return self.activation_dtype == "fp8_static"

    @property
    def local_experts(self) -> int:
        """Number of contiguous experts owned by this rank."""
        return self.num_experts // self.world_size

    def _to_native(self):
        from mscclpp import _mscclpp

        native = _mscclpp.CppMegaMoeConfig()
        for field in fields(self):
            if field.name not in ("weight_dtype", "activation_dtype", "activation_scale"):
                setattr(native, field.name, getattr(self, field.name))
        weight = _mscclpp.CppMegaMoeWeightDtype
        activation = _mscclpp.CppMegaMoeActivationDtype
        native.weight_dtype = weight.Mxfp8 if self.is_w8a16 else weight.Mxfp4
        native.activation_dtype = {
            "bf16": activation.Bf16,
            "fp8_static": activation.Fp8Static,
            "mxfp8": activation.Mxfp8,
        }[self.activation_dtype]
        native.activation_scale = float(self.activation_scale or 1.0)
        return native


def _tensor(tensor, name, shape, dtype, device):
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(tensor.shape)}")
    if tensor.device != device or not tensor.is_cuda:
        raise ValueError(f"{name} must be on {device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous in canonical row-major order")
    if tensor.requires_grad:
        raise ValueError("MegaMoE is an inference-only operation and does not implement autograd")


class MegaMoE:
    """Routed SwiGLU experts with CUDA Graph-compatible MSCCL++ communication.

    Construction is collective, outside graph capture, on one SM100-family GPU per rank
    in the same active NVLink fabric. ``fc1`` and ``fc2`` are packed uint8
    [local_experts, 2*I, H//2] and
    [local_experts, H, I//2], with the even K element in the lower nibble. The
    first I FC1 rows are gate and the second I rows are up. Scales are canonical
    uint8 E8M0 tensors [local_experts, M, K//32]. Weights are packed into
    context-owned allocations, so original tensors may be released after construction.

    Contexts and input views must outlive all ranks' outstanding launches and
    graphs. Do not run two forwards or graph replays concurrently on one context.
    Order use on different streams explicitly with CUDA events. Shared experts,
    squash, unsquash, residuals, and router-weight normalization are not included.

    ``kernel`` selects a ``W4A8KernelConfig`` or prepared ``CompiledKernel``.
    Preparing modules before collective construction is recommended; neither
    forward nor graph replay compiles or tunes. The default uses the builtin
    kernel without a compiler dependency. Local shared experts remain unchanged.

    Pass ``replica=slot.register()`` to enable the extra dispatch ID. Keep the
    home weight shapes and use ``dispatch_stride`` IDs per rank. This opts into JIT.
    """

    def __init__(
        self,
        config: MegaMoEConfig,
        communicator,
        fc1,
        fc1_scale,
        fc2,
        fc2_scale,
        *,
        stream=None,
        kernel=None,
        replica: Replica | None = None,
    ):
        if not isinstance(config, MegaMoEConfig):
            raise TypeError("config must be a MegaMoEConfig")
        if not is_available():
            raise RuntimeError(
                "MSCCL++ was built without native MegaMoE. Rebuild with "
                "-DMSCCLPP_BUILD_EXT_MEGAMOE=ON using CUDA nvcc/ptxas >=13.0."
            )
        import torch
        from mscclpp import _mscclpp
        from .jit import CompiledKernel, W4A8KernelConfig, W8A16KernelConfig, compile_kernel

        if not torch.cuda.is_available() or torch.version.hip:
            raise RuntimeError("Native MegaMoE requires NVIDIA CUDA and an SM100-family GPU; ROCm is unsupported")
        self.config = config
        self.device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(self.device) not in ((10, 0), (10, 3), (10, 7)):
            raise RuntimeError("Native MegaMoE currently requires an SM100-family GPU")
        stream = self._stream(stream)
        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Construct MegaMoE before CUDA Graph capture")
        self._validate_weights(fc1, fc1_scale, fc2, fc2_scale)
        if replica is not None and not isinstance(replica, Replica):
            raise TypeError("replica must be a Replica returned by ExpertSlot.register()")
        self._replica = replica
        if kernel is None:
            kernel = W8A16KernelConfig() if config.is_w8a16 else W4A8KernelConfig()
        if not isinstance(kernel, (W4A8KernelConfig, W8A16KernelConfig, CompiledKernel)):
            raise TypeError("kernel must be W4A8KernelConfig, W8A16KernelConfig, CompiledKernel, or None")
        selected = kernel if isinstance(kernel, (W4A8KernelConfig, W8A16KernelConfig)) else kernel.config
        if config.is_w8a16 and (
            isinstance(kernel, W4A8KernelConfig)
            or (
                isinstance(kernel, CompiledKernel)
                and isinstance(kernel.config, W4A8KernelConfig)
                and kernel.key != "builtin"
            )
        ):
            raise ValueError("W4A8KernelConfig requires weight_dtype='mxfp4'")
        if not config.is_w8a16 and (
            isinstance(kernel, W8A16KernelConfig)
            or (
                isinstance(kernel, CompiledKernel)
                and isinstance(kernel.config, W8A16KernelConfig)
                and kernel.key != "builtin"
            )
        ):
            raise ValueError("W8A16KernelConfig requires weight_dtype='mxfp8'")
        cluster_size = 2 if config.is_w8a16 else selected.cluster_size
        if config.sm_margin > torch.cuda.get_device_properties(self.device).multi_processor_count - cluster_size:
            raise ValueError(f"sm_margin must leave at least {cluster_size} SMs for the selected cluster")
        if isinstance(kernel, (W4A8KernelConfig, W8A16KernelConfig)):
            kernel = compile_kernel(kernel, expert_slot=replica is not None)
        elif kernel.has_expert_slot != (replica is not None):
            raise ValueError("compile_kernel(expert_slot=True) and replica must be used together")
        self._kernel = kernel
        self._native = _mscclpp.CppMegaMoeContext.create(
            communicator,
            config._to_native(),
            fc1.data_ptr(),
            fc1_scale.data_ptr(),
            fc2.data_ptr(),
            fc2_scale.data_ptr(),
            stream.cuda_stream,
            kernel.path,
            replica._native if replica is not None else None,
        )

    @property
    def replica(self) -> Replica | None:
        """The bound source handle, or None for a home-only context."""
        return self._replica

    @property
    def dispatch_stride(self) -> int:
        """Physical IDs per rank, including the optional replica ID after the home experts."""
        return self.config.local_experts + int(self.replica is not None)

    @property
    def kernel_config(self):
        """Routed specialization selected before context construction."""
        return self._kernel.config

    @property
    def effective_kernel_config(self):
        """Actual tile and pipeline values used by the native kernel."""
        policy = {
            "tile_m": self._native.kernel_tile_m,
            "tile_n": self._native.kernel_tile_n,
            "tile_k": self._native.kernel_tile_k,
            "load_stages": self._native.kernel_load_stages,
            "num_warps": self._native.kernel_num_warps,
            "transfer_registers": self._native.kernel_transfer_registers,
            "load_warps": self._native.kernel_load_warps,
            "epilogue_tokens": self._native.kernel_epilogue_tokens,
            "epilogue_warps": self._native.kernel_epilogue_warps,
            "epilogue_registers": self._native.kernel_epilogue_registers,
            "dispatch_chunk": self._native.kernel_dispatch_chunk,
            "dispatch_warps": self._native.kernel_dispatch_warps,
            "dispatch_stages": self._native.kernel_dispatch_stages,
            "fixed_token_count": self._native.kernel_fixed_token_count,
            "expert_major_tasks": self._native.kernel_expert_major_tasks,
            "cache_weights": self._native.kernel_cache_weights,
            "adaptive_cache_weights": self._native.kernel_adaptive_cache_weights,
            "balanced_token_tiles": self._native.kernel_balanced_token_tiles,
            "balanced_token_alignment": self._native.kernel_balanced_token_alignment,
            "offload_output_store": self._native.kernel_offload_output_store,
            "spread_cluster_scheduling": self._native.kernel_spread_cluster_scheduling,
            "dynamic_scheduling": self._native.kernel_dynamic_scheduling,
            "bulk_reduce_combine": self._native.kernel_bulk_reduce_combine,
            "cluster_size": self._native.kernel_cluster_size,
        }
        if self.config.is_w8a16:
            policy["transform_stages"] = self._native.kernel_transform_stages
        return policy

    @property
    def kernel_id(self):
        """Content-addressed JIT key, or ``builtin`` for the default kernel."""
        return self._native.kernel_id

    @property
    def shared_bytes(self):
        """Dynamic shared-memory bytes per CTA for the selected native kernel."""
        return self._native.shared_bytes

    def _validate_weights(self, fc1, fc1_scale, fc2, fc2_scale):
        import torch

        e, h, i = self.config.local_experts, self.config.hidden, self.config.intermediate
        fc1_shape = (e, 2 * i, h if self.config.is_w8a16 else h // 2)
        fc2_shape = (e, h, i if self.config.is_w8a16 else i // 2)
        weight_dtype = torch.float8_e4m3fn if self.config.is_w8a16 else torch.uint8
        _tensor(fc1, "fc1", fc1_shape, weight_dtype, self.device)
        _tensor(fc1_scale, "fc1_scale", (e, 2 * i, h // 32), torch.uint8, self.device)
        _tensor(fc2, "fc2", fc2_shape, weight_dtype, self.device)
        _tensor(fc2_scale, "fc2_scale", (e, h, i // 32), torch.uint8, self.device)

    def update_weights(self, fc1, fc1_scale, fc2, fc2_scale, *, stream=None):
        """Repack canonical local weights in-place without rebuilding IPC mappings or CUDA Graphs.

        Enqueues weight packing asynchronously on ``stream``. Caller-owned weight tensors
        must remain valid until ``stream`` completes.
        """
        stream = self._stream(stream)
        self._validate_weights(fc1, fc1_scale, fc2, fc2_scale)
        self._native.update_weights(
            fc1.data_ptr(),
            fc1_scale.data_ptr(),
            fc2.data_ptr(),
            fc2_scale.data_ptr(),
            stream.cuda_stream,
        )

    def _stream(self, stream):
        import torch

        if stream is None:
            return torch.cuda.current_stream(self.device)
        if not isinstance(stream, torch.cuda.Stream) or stream.device != self.device:
            raise ValueError(f"stream must be a torch.cuda.Stream on {self.device}")
        return stream

    @property
    def cta_count(self) -> int:
        """Actual persistent CTA count after SM-margin and occupancy limits."""
        return self._native.cta_count

    @property
    def workspace_bytes(self) -> dict:
        """Symmetric/private byte sizes (packed weights are not included)."""
        return {"symmetric": self._native.symmetric_bytes, "private": self._native.private_bytes}

    def input_view(self, num_tokens=None):
        """Return a zero-copy BF16 [T,H] Torch view that owns the native context.

        A squash/projection kernel may write directly here before ``forward`` on
        the same stream. Passing this exact view skips the input staging copy.
        Taking slices preserves the underlying DLPack storage owner.
        """
        import torch

        if num_tokens is None:
            num_tokens = self.config.max_tokens
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int):
            raise TypeError("num_tokens must be an integer")
        return torch.utils.dlpack.from_dlpack(self._native.input_dlpack(num_tokens))

    def weight_views(self):
        """Return zero-copy uint8 [local_experts, bytes_per_expert] views of packed weights.

        Returns ``(fc1, fc1_scale, fc2, fc2_scale)`` backed directly by the context's
        internal packed weight buffers while keeping the native context alive. Each
        expert slice ``view[e]`` is contiguous and self-contained, enabling in-place
        P2P expert migration or replication (e.g., EPLB) without repacking or
        recapturing CUDA Graphs.
        """
        import torch

        return tuple(torch.utils.dlpack.from_dlpack(cap) for cap in self._native.weight_dlpacks())

    def wait_until_started(self, stream):
        """Order ``stream`` after the latest signaled forward enters its kernel.

        Call after ``forward(..., signal_start=True)``. This waits for kernel entry,
        not output readiness, and uses a non-resident CUDA stream memory wait.
        It is graph-capturable. Join this consumer before another forward/replay
        reuses the context; ordinary producer-input ordering remains caller-owned.
        """
        import torch

        stream = self._stream(stream)
        with torch.cuda.device(self.device):
            self._native.wait_until_started(stream.cuda_stream)

    def forward_shared(self, inputs, *, output=None, stream=None):
        """Enqueue one unweighted local W8A16 expert and return BF16 [T,H] output on ``stream``."""
        import torch

        if (
            not self.config.is_w8a16
            or self.config.combine_route_weights
            or (
                self.config.world_size,
                self.config.num_experts,
                self.config.top_k,
            )
            != (1, 1, 1)
        ):
            raise ValueError("forward_shared requires weight_dtype='mxfp8', world_size=1, num_experts=1, and top_k=1")
        stream = self._stream(stream)
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 2:
            raise ValueError("inputs must be a rank-2 torch.Tensor")
        t, h = inputs.shape
        if t > self.config.max_tokens:
            raise ValueError("input token count exceeds max_tokens")
        _tensor(inputs, "inputs", (t, self.config.hidden), torch.bfloat16, self.device)
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            if output is None:
                output = torch.empty((t, h), dtype=torch.bfloat16, device=self.device)
            _tensor(output, "output", (t, h), torch.bfloat16, self.device)
            inputs.record_stream(stream)
            output.record_stream(stream)
            self._native.forward_shared(inputs.data_ptr(), output.data_ptr(), t, stream.cuda_stream)
        return output

    def forward(
        self,
        inputs,
        topk_ids,
        topk_weights,
        *,
        input_scales=None,
        output=None,
        stream=None,
        validate_routing=False,
        signal_start=False,
        replica_enabled=None,
    ):
        """Enqueue routed experts and return BF16 output on ``stream``.

        ``inputs`` is BF16, ``topk_ids`` is int32, and ``topk_weights`` is float32.
        In ``compute_only=True`` mode, accepts rank-major ``[world_size, T, H]``
        dispatched inputs (FP8 E4M3 + ``input_scales`` for W4A8, BF16 for W8A16)
        and writes per-slot BF16 ``[world_size, T, top_k, H]`` output for
        ``DIRECT_SEND`` combine.
        IDs must be in [0, world_size * dispatch_stride); weights must be finite. Every rank must
        participate in the same launch order, but token counts may differ or be
        zero. Optional value validation synchronizes and is forbidden in capture;
        ordinary validation of shape/dtype/contiguity is always performed.
        W4A8 ``fixed_token_count=True`` is a captured-decode opt-in: captured
        input row counts must match across ranks, but masked routes may differ.
        Use expert ID -1 for unused slots, including every slot of a padded row.

        Pass an output allocated before capture for stable graph replay storage.
        The caller must preserve graph inputs/outputs and this context across
        replays. Stream dependencies for producer tensors remain caller-owned.

        ``signal_start=True`` enables ``wait_until_started`` for a subsequent
        consumer stream. It adds a device-flag reset/event before kernel launch;
        the default path does not enqueue these operations.

        ``replica_enabled`` is an optional scalar CUDA bool shared with the caller's
        dispatch map selection. False skips the copy; IDs must then target home
        slots only. None enables every installed replica. Keep graph inputs alive.
        """
        import torch

        stream = self._stream(stream)
        if not isinstance(signal_start, bool):
            raise TypeError("signal_start must be bool")
        if replica_enabled is not None:
            if self.replica is None:
                raise ValueError("replica_enabled requires a replica")
            _tensor(replica_enabled, "replica_enabled", (), torch.bool, self.device)
            replica_enabled.record_stream(stream)
        if self.config.compute_only:
            if not isinstance(inputs, torch.Tensor) or inputs.ndim not in (2, 3):
                raise ValueError("compute_only inputs must be a rank-2 or rank-3 torch.Tensor")
            w, h, k = self.config.world_size, self.config.hidden, self.config.top_k
            if inputs.ndim == 3:
                if inputs.shape[0] != w:
                    raise ValueError(f"inputs leading dimension must be world_size ({w})")
                t = inputs.shape[1]
                in_shape = (w, t, h)
            else:
                if inputs.shape[0] % w:
                    raise ValueError(f"inputs row count must be divisible by world_size ({w})")
                t = inputs.shape[0] // w
                in_shape = (w * t, h)
            if t > self.config.max_tokens:
                raise ValueError("input token count exceeds max_tokens")
            in_dtype = torch.bfloat16 if self.config.is_w8a16 else torch.float8_e4m3fn
            _tensor(inputs, "inputs", in_shape, in_dtype, self.device)
            ids_shape = (w, t, k) if isinstance(topk_ids, torch.Tensor) and topk_ids.ndim == 3 else (w * t, k)
            _tensor(topk_ids, "topk_ids", ids_shape, torch.int32, self.device)
            if topk_weights is not None or not self.config.combine_route_weights:
                w_shape = (w, t, k) if isinstance(topk_weights, torch.Tensor) and topk_weights.ndim == 3 else (w * t, k)
                _tensor(topk_weights, "topk_weights", w_shape, torch.float32, self.device)
            if not self.config.is_w8a16 and not self.config.is_static_fp8:
                s_shape = (
                    (w, t, h // 32)
                    if isinstance(input_scales, torch.Tensor) and input_scales.ndim == 3
                    else (w * t, h // 32)
                )
                _tensor(input_scales, "input_scales", s_shape, torch.uint8, self.device)
            elif input_scales is not None:
                raise ValueError("input_scales is supported only for W4A8 MXFP8 compute_only")
            with torch.cuda.device(self.device), torch.cuda.stream(stream):
                if output is None:
                    output = torch.empty((w, t, k, h), dtype=torch.bfloat16, device=self.device)
                out_shape = (w, t, k, h) if isinstance(output, torch.Tensor) and output.ndim == 4 else (w * t, k, h)
                _tensor(output, "output", out_shape, torch.bfloat16, self.device)
                for tensor in (inputs, topk_ids, topk_weights, input_scales, output):
                    if tensor is not None:
                        tensor.record_stream(stream)
                self._native.forward(
                    inputs.data_ptr(),
                    topk_ids.data_ptr(),
                    0 if topk_weights is None else topk_weights.data_ptr(),
                    output.data_ptr(),
                    t,
                    stream.cuda_stream,
                    signal_start,
                    0 if input_scales is None else input_scales.data_ptr(),
                )
            return output

        if input_scales is not None:
            raise ValueError("input_scales is only supported when compute_only=True")
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 2:
            raise ValueError("inputs must be a rank-2 torch.Tensor")
        t, h = inputs.shape
        if t > self.config.max_tokens:
            raise ValueError("input token count exceeds max_tokens")
        _tensor(inputs, "inputs", (t, self.config.hidden), torch.bfloat16, self.device)
        _tensor(topk_ids, "topk_ids", (t, self.config.top_k), torch.int32, self.device)
        _tensor(topk_weights, "topk_weights", (t, self.config.top_k), torch.float32, self.device)
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            if validate_routing:
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError("validate_routing=True is not CUDA Graph capturable")
                limit = self.config.world_size * self.dispatch_stride
                if not bool(((topk_ids >= 0) & (topk_ids < limit)).all()):
                    raise ValueError(f"routing IDs must be in [0, {limit})")
                if replica_enabled is not None and not bool(replica_enabled):
                    if bool((topk_ids % self.dispatch_stride == self.config.local_experts).any()):
                        raise ValueError("replica IDs are invalid when replica_enabled is false")
                if not bool(torch.isfinite(topk_weights).all()):
                    raise ValueError("router weights must be finite")
            if output is None:
                output = torch.empty((t, h), dtype=torch.bfloat16, device=self.device)
            _tensor(output, "output", (t, h), torch.bfloat16, self.device)
            # Record allocator use on the launch stream without a host wait.
            for tensor in (inputs, topk_ids, topk_weights, output):
                tensor.record_stream(stream)
            self._native.forward(
                inputs.data_ptr(),
                topk_ids.data_ptr(),
                topk_weights.data_ptr(),
                output.data_ptr(),
                t,
                stream.cuda_stream,
                signal_start,
                0,
                0 if replica_enabled is None else replica_enabled.data_ptr(),
            )
        return output

    __call__ = forward
