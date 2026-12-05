# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Unfused MoE layer composing a communication adapter and local expert MLP adapter."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import MoEBenchConfig
from ..reference import unfused_reference_output
from .base import MoELayerBackend


def _is_torch(obj: Any) -> bool:
    return hasattr(obj, "detach")


class IdentityCompute:
    """Identity expert MLP returning dispatched tokens unchanged (exact EP verification)."""

    def setup(
        self,
        config: MoEBenchConfig,
        rank: int,
        counts: list[int],
        device: Any,
        *,
        max_tokens_per_rank: int | None = None,
    ) -> None:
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
    raise ValueError(f"Unsupported communication backend: {name!r}")


def _create_compute(name: str) -> Any:
    if name == "flashinfer":
        from .compute_flashinfer import FlashInferCompute

        return FlashInferCompute()
    if name == "identity":
        return IdentityCompute()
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
        self.comm = comm or _create_comm(config.comm)
        self.compute = compute or _create_compute(config.compute)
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
        if not (will_adapt and has_routed):
            shape = (self.config.experts_per_rank, self.config.world_size * inputs.shape[0], self.config.hidden)
            if _is_torch(inputs):
                import torch

                self.recv = torch.empty(shape, dtype=inputs.dtype, device=self.device)
                self.expert_output = torch.empty_like(self.recv)
            else:
                self.recv = np.empty(shape, dtype=inputs.dtype)
                self.expert_output = np.empty_like(self.recv)
        if _is_torch(inputs):
            import torch

            self.output = torch.empty_like(inputs)
        else:
            self.output = np.empty_like(inputs)

        self.compute.setup(self.config, self.rank, self.counts, self.device, max_tokens_per_rank=inputs.shape[0])
        self.comm.setup(
            self.config, self.rank, inputs, topk_ids, topk_weights, self.recv, self.expert_output, self.output
        )
        self.uses_routed = bool(self.comm.adapt_layout and has_routed)

        tokens, counts_t = self.comm.dispatch()
        self.native_recv = tokens
        if (
            not self.comm.adapt_layout
            and hasattr(self.compute, "set_expert_stride")
            and getattr(tokens, "ndim", 0) >= 2
        ):
            self.compute.set_expert_stride(tokens.shape[1])
        if self.comm.adapt_layout and not self.uses_routed:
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
        self._run_compute(tokens)
        self.comm.combine()
        if _is_torch(inputs):
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)

    def _run_compute(self, tokens: Any) -> Any:
        if not self.comm.adapt_layout:
            return self.compute.compute(tokens, self.expert_output)
        if self.total_routes == 0:
            return self.comm.combine_buffer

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
                return self.compute.compute_routed(
                    native, routes, self.comm.route_weights.reshape(-1, topk), self.comm.combine_buffer.view(-1, hidden)
                )
            rows = routes // topk
            self.recv.view(-1, hidden).index_copy_(0, self._slots, native.index_select(0, rows))
            self.compute.compute(self.recv, self.expert_output)
            vals = self.expert_output.view(-1, hidden).index_select(0, self._slots).float()
            vals.mul_(self.comm.route_weights.reshape(-1).index_select(0, routes).unsqueeze(1))
            self._accumulator.zero_()
            self._accumulator.scatter_add_(0, rows.unsqueeze(1).expand(-1, hidden), vals)
            self.comm.combine_buffer.reshape_as(self._accumulator).copy_(self._accumulator)
            return self.comm.combine_buffer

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
        np.copyto(self.comm.combine_buffer.reshape(self._accumulator.shape), self._accumulator)
        return self.comm.combine_buffer

    def _step(self, events: list[Any] | None = None, stream: Any = None) -> Any:
        if events is not None:
            events[0].record(stream)
        tokens, _ = self.comm.dispatch()
        if events is not None:
            events[1].record(stream)
        self._run_compute(tokens) if self.mlp_graph is None else self.mlp_graph.replay()
        if events is not None:
            events[2].record(stream)
        self.comm.combine()
        if events is not None:
            events[3].record(stream)
        return self.output

    def run_layer(self, inputs, topk_ids, topk_weights, *, events=None) -> Any:
        stream = None
        if _is_torch(inputs):
            import torch

            stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        return self._step(events=events, stream=stream)

    def capture_graph(self, mode: str, batch_size: int) -> bool:
        if mode == "none":
            return False
        import torch

        if mode == "mlp":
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
            with torch.cuda.graph(self.layer_graph, stream=s):
                for _ in range(batch_size):
                    self._step(stream=s)
            torch.cuda.synchronize(self.device)
            return True
        raise ValueError(f"Unsupported graph mode: {mode!r}")

    def replay_graph(self) -> Any:
        self.layer_graph.replay()
        return self.output

    def supports_phases(self) -> bool:
        return self.layer_graph is None

    def reference_output(self, inputs, topk_ids, topk_weights):
        return unfused_reference_output(self.config, inputs, topk_ids, topk_weights)

    def metadata(self) -> dict[str, Any]:
        return {
            "layer_backend": "unfused",
            "expert_major_buffers_allocated": self.recv is not None,
            "adapted_layout": bool(self.comm.adapt_layout),
            "routed_compute_path": self.uses_routed,
            **self.comm.metadata(),
            **self.compute.metadata(routed=self.uses_routed),
        }

    def close(self) -> None:
        self.mlp_graph = self.layer_graph = self.native_recv = None
        if hasattr(self.compute, "close"):
            self.compute.close()
        self.comm.close()
