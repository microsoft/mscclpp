# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Unfused MoE layer composing a communication adapter and local expert MLP adapter."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from ..config import MoEBenchConfig
from ..reference import quantize_fp8_static, unfused_reference_output
from .base import MoELayerBackend


def _is_torch(obj: Any) -> bool:
    return hasattr(obj, "detach")


def simulated_gemm_output(
    tokens: Any,
    *,
    dispatch_dtype: str = "bf16",
    fp8_scale: float = 1.0,
    quant: Any = None,
    block_scales: Any = None,
) -> Any:
    """Simulate downstream expert GEMM output: identity for BF16; dequantize for FP8 / MXFP8."""
    scale = getattr(quant, "scale", None)
    if isinstance(scale, tuple):
        scale = scale[0]
    bscales = block_scales if block_scales is not None else getattr(quant, "block_scales", None)
    if dispatch_dtype == "bf16" and scale is None and bscales is None:
        return tokens
    if _is_torch(tokens):
        import torch

        if quant is None and dispatch_dtype == "bf16" and tokens.dtype == torch.bfloat16:
            return tokens
        t = tokens.float()
        if scale is not None or dispatch_dtype == "fp8_e4m3_static":
            s = float(scale if scale is not None else fp8_scale)
            return (t / s).to(torch.bfloat16)
        if bscales is not None:
            if bscales.dtype == torch.uint8 or dispatch_dtype == "mxfp8_e4m3":
                scales = torch.ldexp(
                    torch.ones_like(bscales, dtype=torch.float32),
                    bscales.to(torch.int32) - 127,
                )
                blocks = t.reshape(*t.shape[:-1], t.size(-1) // 32, 32)
                return (blocks * scales.unsqueeze(-1)).reshape(t.shape).to(torch.bfloat16)
            blocks = t.reshape(*t.shape[:-1], t.size(-1) // 128, 128)
            return (blocks * bscales.unsqueeze(-1)).reshape(t.shape).to(torch.bfloat16)
        return t.to(torch.bfloat16)

    t = np.asarray(tokens, dtype=np.float32)
    if scale is not None or dispatch_dtype == "fp8_e4m3_static":
        s = float(scale if scale is not None else fp8_scale)
        return (t / s).astype(np.float32)
    if bscales is not None:
        bs = np.asarray(bscales)
        if bs.dtype == np.uint8 or dispatch_dtype == "mxfp8_e4m3":
            scales = np.ldexp(np.ones(bs.shape, dtype=np.float32), bs.astype(np.int32) - 127)
            blocks = t.reshape(*t.shape[:-1], t.shape[-1] // 32, 32)
            return (blocks * scales[..., None]).reshape(t.shape).astype(np.float32)
        blocks = t.reshape(*t.shape[:-1], t.shape[-1] // 128, 128)
        return (blocks * bs.astype(np.float32)[..., None]).reshape(t.shape).astype(np.float32)
    return t


class IdentityCompute:
    """Identity expert MLP returning dispatched tokens unchanged (exact EP verification)."""

    def setup(self, config: MoEBenchConfig, rank: int, counts: list[int], device: Any) -> None:
        self.counts = list(counts)

    def compute(self, tokens: Any, out: Any) -> Any:
        out.copy_(tokens) if hasattr(out, "copy_") else np.copyto(out, tokens)
        return out

    def metadata(self, *, routed: bool = False) -> dict[str, Any]:
        return {
            "compute_backend": "identity",
            "compute_output_layout": "bf16_native_routed_weighted" if routed else "bf16_expert_major_unweighted",
            "compute_routing": "identity_weighted_reduce" if routed else "identity_copy",
        }

    def close(self) -> None:
        pass


def _create_comm(name: str) -> Any:
    if name == "mscclpp-ep":
        from .comm_mscclpp import MscclppEPComm

        return MscclppEPComm()
    if name == "nccl-ep":
        from .comm_nccl import NcclEPComm

        return NcclEPComm()
    if name == "deepep":
        from .comm_deepep import DeepEPComm

        return DeepEPComm()
    raise ValueError(f"Unsupported communication backend: {name!r}")


def _create_compute(name: str) -> Any:
    if name == "flashinfer":
        from .compute_flashinfer import FlashInferCompute

        return FlashInferCompute()
    if name == "identity":
        return IdentityCompute()
    if name == "none":
        return None
    raise ValueError(f"Unsupported compute backend: {name!r}")


class UnfusedMoELayer(MoELayerBackend):
    """Composes communication + compute adapters; skips unused expert-major buffers when routed."""

    def __init__(
        self,
        config: MoEBenchConfig,
        rank: int,
        device: Any,
        *,
        comm: Any = None,
        compute: Any = None,
    ) -> None:
        super().__init__(config, rank, device)
        self.comm_only = config.compute == "none"
        self.comm = comm or _create_comm(config.comm)
        self.compute = None if self.comm_only else (compute or _create_compute(config.compute))
        self.recv = self.expert_output = self.output = self.native_recv = None
        self.mlp_graph = self.layer_graph = self._accumulator = self._slots = None
        self.counts: list[int] = []
        self.total_routes, self.uses_routed = 0, False

    def setup(self, inputs, topk_ids, topk_weights, *, active_tokens=None, local_counts=None) -> None:
        self.inputs, self.topk_ids, self.topk_weights = inputs, topk_ids, topk_weights
        self.counts = list(local_counts) if local_counts is not None else [0] * self.config.experts_per_rank
        self.total_routes = sum(self.counts)

        will_adapt = (
            self.comm.uses_adapted_layout(self.config)
            if hasattr(self.comm, "uses_adapted_layout")
            else bool(getattr(self.comm, "adapt_layout", False))
        )
        has_routed = hasattr(self.compute, "compute_routed")
        if not (will_adapt and (has_routed or self.comm_only)):
            shape = (self.config.experts_per_rank, self.config.world_size * inputs.shape[0], self.config.hidden)
            alloc_recv = will_adapt or self.config.dispatch_dtype == "bf16"
            if _is_torch(inputs):
                import torch

                self.expert_output = torch.empty(shape, dtype=inputs.dtype, device=self.device)
                if alloc_recv:
                    self.recv = torch.empty_like(self.expert_output)
            else:
                self.expert_output = np.empty(shape, dtype=inputs.dtype)
                if alloc_recv:
                    self.recv = np.empty_like(self.expert_output)
        if _is_torch(inputs):
            import torch

            self.output = torch.empty_like(inputs)
        else:
            self.output = np.empty_like(inputs)

        if self.compute is not None:
            self.compute.setup(self.config, self.rank, self.counts, self.device)
        comm_recv = None if will_adapt else self.recv
        self.comm.setup(
            self.config, self.rank, inputs, topk_ids, topk_weights, comm_recv, self.expert_output, self.output
        )
        self.uses_routed = bool(not self.comm_only and self.comm.adapt_layout and has_routed)
        if self._mxfp8_handoff and not self.uses_routed:
            raise ValueError(
                "--dispatch-dtype mxfp8_e4m3 with --compute flashinfer requires the routed rank_major path"
            )

        tokens, counts_t = self.comm.dispatch()
        self.native_recv = tokens
        if not self.comm_only and self.comm.adapt_layout and not self.uses_routed:
            rows = self.comm.combine_buffer.reshape(-1, self.config.hidden).shape[0]
            slots = [e * self.recv.shape[1] + r for e, c in enumerate(self.counts) for r in range(c)]
            if _is_torch(inputs):
                import torch

                self._accumulator = torch.empty((rows, self.config.hidden), device=self.device, dtype=torch.float32)
                self._slots = torch.tensor(slots, dtype=torch.int64, device=self.device)
            else:
                self._accumulator, self._slots = np.empty((rows, self.config.hidden), dtype=np.float32), np.asarray(
                    slots, dtype=np.int64
                )
        if counts_t is not None:
            actual = counts_t.detach().cpu().tolist() if _is_torch(counts_t) else list(counts_t)
            if actual != self.counts:
                raise RuntimeError(f"Dispatch counts {actual} differ from fixed routing {self.counts}")
        if self.total_routes == 0 and self.comm.combine_buffer is not None:
            (
                self.comm.combine_buffer.zero_()
                if hasattr(self.comm.combine_buffer, "zero_")
                else self.comm.combine_buffer.fill(0)
            )
        if self.comm_only:
            self._stage_comm_only_output(tokens)
        else:
            tune_ctx = (
                self.compute.autotune_context()
                if hasattr(self.compute, "autotune_context")
                else contextlib.nullcontext()
            )
            with tune_ctx:
                self._run_compute(tokens)
        self.comm.combine()
        if _is_torch(inputs):
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)

    def _write_combine_buffer(self, staged: Any, buf: Any) -> Any:
        """Write staged expert outputs into combine_buffer, quantizing to static FP8 if configured."""
        if _is_torch(buf):
            target = buf.reshape_as(staged) if hasattr(buf, "reshape_as") else buf
            if self.config.combine_dtype == "fp8_e4m3_static":
                target.copy_(quantize_fp8_static(staged, self.config.fp8_scale))
            else:
                target.copy_(staged.to(buf.dtype))
            return buf
        arr = np.asarray(staged, dtype=np.float32)
        if self.config.combine_dtype == "fp8_e4m3_static":
            arr = np.clip(arr * float(self.config.fp8_scale), -448.0, 448.0).astype(np.float32)
        np.copyto(buf.reshape(arr.shape), arr)
        return buf

    def _stage_comm_only_output(self, tokens: Any) -> Any:
        """Populate combine input buffer outside the timed loop for --compute none."""
        buf = self.comm.combine_buffer
        if buf is None:
            return None
        dequant = simulated_gemm_output(
            tokens,
            dispatch_dtype=self.config.dispatch_dtype,
            fp8_scale=self.config.fp8_scale,
            quant=getattr(self.comm, "last_quant", None),
        )
        valid_rows = getattr(self.comm, "route_valid_rows", None)
        comm_weights_in_combine = bool(getattr(self.comm, "combine_applies_weights", False))
        if not self.comm.adapt_layout or comm_weights_in_combine or self.comm.route_ids is None:
            if _is_torch(buf):
                import torch

                staged = dequant.float() if valid_rows is not None else dequant
                if valid_rows is not None:
                    staged = torch.where(valid_rows.reshape(*staged.shape[:-1], 1), staged, 0.0)
                return self._write_combine_buffer(staged, buf)
            staged = np.asarray(dequant, dtype=np.float32)
            if valid_rows is not None:
                staged = np.where(np.asarray(valid_rows).reshape(*staged.shape[:-1], 1), staged, 0.0)
            return self._write_combine_buffer(staged, buf)
        if self.total_routes == 0:
            return buf

        ids = self.comm.route_ids - self.comm.route_id_base
        topk = ids.shape[-1]
        experts = len(self.counts)
        if _is_torch(dequant):
            import torch

            valid = (ids >= 0) & (ids < experts)
            if valid_rows is not None:
                valid = valid & valid_rows.reshape(*ids.shape[:-1], 1)
            tok_f = dequant.float()
            staged = torch.zeros_like(tok_f)
            for lane in range(topk):
                w = self.comm.route_weights[..., lane].masked_fill(~valid[..., lane], 0.0)
                staged.addcmul_(tok_f, w.unsqueeze(-1))
            return self._write_combine_buffer(staged, buf)

        valid = (ids >= 0) & (ids < experts)
        if valid_rows is not None:
            valid = valid & np.asarray(valid_rows).reshape(*ids.shape[:-1], 1)
        tok_f = np.asarray(dequant, dtype=np.float32)
        staged = np.zeros_like(tok_f, dtype=np.float32)
        for lane in range(topk):
            w = np.where(valid[..., lane], self.comm.route_weights[..., lane], 0.0)
            staged += tok_f * w[..., None]
        return self._write_combine_buffer(staged, buf)

    def refresh_input(self, inputs: Any) -> None:
        self.inputs = inputs
        if hasattr(self.comm, "refresh_input"):
            self.comm.refresh_input(inputs)
        if self.comm_only:
            tokens, _ = self.comm.dispatch()
            self._stage_comm_only_output(tokens)
            self.comm.combine()

    @property
    def _mxfp8_handoff(self) -> bool:
        """MXFP8 dispatch feeds FlashInfer directly instead of being dequantized to BF16 first."""
        return self.config.compute == "flashinfer" and self.config.dispatch_dtype == "mxfp8_e4m3"

    def _run_compute(self, tokens: Any) -> Any:
        if self.config.dispatch_dtype != "bf16" and not self._mxfp8_handoff:
            tokens = simulated_gemm_output(
                tokens,
                dispatch_dtype=self.config.dispatch_dtype,
                fp8_scale=self.config.fp8_scale,
                quant=getattr(self.comm, "last_quant", None),
            )
        if not self.comm.adapt_layout:
            return self.compute.compute(tokens, self.expert_output)
        if self.total_routes == 0:
            return self.comm.combine_buffer
        if getattr(self.comm, "combine_applies_weights", False) or self.comm.route_ids is None:
            if self.config.compute == "identity":
                return self.compute.compute(tokens, self.comm.combine_buffer)
            raise ValueError(
                f"--compute {self.config.compute} is not supported when the communication adapter "
                "applies combine weights or omits recv topk_ids; use --compute none or --compute identity"
            )

        ids = self.comm.route_ids - self.comm.route_id_base
        valid = getattr(self.comm, "route_valid_rows", None)
        topk, hidden, experts = self.comm.route_ids.shape[-1], self.config.hidden, len(self.counts)
        native = tokens.reshape(-1, hidden)

        if _is_torch(tokens):
            import torch

            if valid is not None:
                ids = ids.reshape(valid.numel(), -1).masked_fill(~valid[:, None], -1)
            ids = ids.reshape(-1)
            keys = torch.where((ids >= 0) & (ids < experts), ids, experts).to(
                torch.uint8 if experts < 255 else torch.int32
            )
            routes = torch.argsort(keys, stable=True)[: self.total_routes]
            if self.uses_routed:
                extra = {"scales": self.comm.last_quant.block_scales} if self._mxfp8_handoff else {}
                return self.compute.compute_routed(
                    native,
                    routes,
                    self.comm.route_weights.reshape(-1, topk),
                    self.comm.combine_buffer.view(-1, hidden),
                    **extra,
                )
            rows = routes // topk
            self.recv.view(-1, hidden).index_copy_(0, self._slots, native.index_select(0, rows))
            self.compute.compute(self.recv, self.expert_output)
            vals = self.expert_output.view(-1, hidden).index_select(0, self._slots).float()
            vals.mul_(self.comm.route_weights.reshape(-1).index_select(0, routes).unsqueeze(1))
            self._accumulator.zero_()
            self._accumulator.scatter_add_(0, rows.unsqueeze(1).expand(-1, hidden), vals)
            return self._write_combine_buffer(self._accumulator, self.comm.combine_buffer)

        # NumPy fallback kept for Torch-free CPU unit tests.
        if valid is not None:
            ids = np.where(valid[:, None], ids.reshape(valid.size, -1), -1)
        ids = ids.reshape(-1)
        routes = np.argsort(np.where((ids >= 0) & (ids < experts), ids, experts), kind="stable")[: self.total_routes]
        if self.uses_routed:
            return self.compute.compute_routed(
                native, routes, self.comm.route_weights.reshape(-1, topk), self.comm.combine_buffer.reshape(-1, hidden)
            )
        rows = routes // topk
        self.recv.reshape(-1, hidden)[self._slots] = native[rows]
        self.compute.compute(self.recv, self.expert_output)
        vals = (
            self.expert_output.reshape(-1, hidden)[self._slots].astype(np.float32)
            * self.comm.route_weights.reshape(-1)[routes, None]
        )
        self._accumulator.fill(0.0)
        np.add.at(self._accumulator, rows, vals)
        return self._write_combine_buffer(self._accumulator, self.comm.combine_buffer)

    def _step(self, events: list[Any] | None = None, stream: Any = None) -> Any:
        if events is not None:
            events[0].record(stream)
        tokens, _ = self.comm.dispatch()
        if events is not None:
            events[1].record(stream)
        if not self.comm_only:
            self._run_compute(tokens) if self.mlp_graph is None else self.mlp_graph.replay()
            if events is not None:
                events[2].record(stream)
        res = self.comm.combine()
        if events is not None:
            events[-1].record(stream)
        return res if res is not None else self.output

    def run_layer(self, inputs, topk_ids, topk_weights, *, events=None) -> Any:
        stream = None
        if _is_torch(inputs):
            import torch

            stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        return self._step(events=events, stream=stream)

    def run_verify(self, inputs, topk_ids, topk_weights) -> Any:
        """Run one verification roundtrip; stages from the same dispatch for --compute none."""
        if not self.comm_only:
            return (
                self.replay_graph() if self.layer_graph is not None else self.run_layer(inputs, topk_ids, topk_weights)
            )
        tokens, _ = self.comm.dispatch()
        self._stage_comm_only_output(tokens)
        res = self.comm.combine()
        return res if res is not None else self.output

    def capture_graph(self, mode: str, batch_size: int) -> bool:
        if mode == "none" or (mode == "mlp" and self.comm_only):
            return False
        import torch

        if mode == "mlp":
            if self.config.comm == "deepep" or (
                self.config.comm == "mscclpp-ep"
                and self.config.comm_mode == "latency"
                and self.config.effective_layout == "expert_major"
                and self.config.dispatch_dtype != "bf16"
            ):
                raise ValueError(
                    "--graph mlp is not supported when dispatch allocates fresh receive/scale buffers per call; "
                    "use --graph layer or --graph none"
                )
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._run_compute(self.native_recv)
            torch.cuda.current_stream().wait_stream(s)
            self.mlp_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.mlp_graph, stream=s):
                self._run_compute(self.native_recv)
            torch.cuda.synchronize(self.device)
            return False
        if mode == "layer":
            s = torch.cuda.current_stream()
            self.layer_graph = torch.cuda.CUDAGraph()
            captured_out = None
            with torch.cuda.graph(self.layer_graph, stream=s):
                for _ in range(batch_size):
                    captured_out = self._step(stream=s)
            self._layer_graph_output = captured_out
            torch.cuda.synchronize(self.device)
            return True
        raise ValueError(f"Unsupported graph mode: {mode!r}")

    def replay_graph(self) -> Any:
        self.layer_graph.replay()
        return self._layer_graph_output if self._layer_graph_output is not None else self.output

    def supports_phases(self) -> bool:
        return self.layer_graph is None

    def reference_output(self, inputs, topk_ids, topk_weights):
        return unfused_reference_output(self.config, inputs, topk_ids, topk_weights)

    def metadata(self) -> dict[str, Any]:
        compute_meta = (
            {"compute_backend": "none", "compute_output_layout": "comm_only", "compute_routing": "none"}
            if self.compute is None
            else self.compute.metadata(routed=self.uses_routed)
        )
        return {
            "layer_backend": "unfused",
            "expert_major_buffers_allocated": self.recv is not None,
            "adapted_layout": bool(self.comm.adapt_layout),
            "routed_compute_path": self.uses_routed,
            **self.comm.metadata(),
            **compute_meta,
        }

    def close(self) -> None:
        self.mlp_graph = self.layer_graph = self._layer_graph_output = self.native_recv = None
        if hasattr(self.compute, "close"):
            self.compute.close()
        self.comm.close()
