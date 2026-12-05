# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""MSCCL++ native EP communication adapter (latency & throughput, configurable combine mode)."""

from __future__ import annotations

from typing import Any

from ..config import MoEBenchConfig


def _received_tokens(ids, rank: int, world: int, experts_per_rank: int) -> int:
    import torch
    import torch.distributed as dist

    dests = torch.zeros(world, dtype=torch.int64)
    host = ids.detach().cpu()
    owners = torch.where(host >= 0, host.div(experts_per_rank, rounding_mode="floor"), -1)
    for dst in range(world):
        dests[dst] = int((owners == dst).any(dim=1).sum())
    if world > 1:
        dist.all_reduce(dests)
    return int(dests[rank])


class MscclppEPComm:
    """MSCCL++ ``mscclpp.ep.MoECommunicator`` adapter with configurable ``combine_mode``."""

    adapt_layout: bool = False
    route_id_base: int = 0
    route_ids: Any = None
    route_weights: Any = None
    route_valid_rows: Any = None
    combine_buffer: Any = None

    def __init__(self) -> None:
        self.comm = self.group = self.handle = self.prepare_handle = self.prepare_counts = None
        self.x = self._device = None
        self._meta: dict[str, Any] = {}

    def uses_adapted_layout(self, config: MoEBenchConfig) -> bool:
        return config.effective_layout != "expert_major"

    def setup(self, config, rank, inputs, topk_ids, topk_weights, recv, expert_output, output) -> None:
        import torch
        import torch.distributed as dist
        import mscclpp
        import mscclpp.ep as ep

        self._device = getattr(inputs, "device", None)
        self.mode, self.layout, self.combine_mode_name = config.comm_mode, config.effective_layout, config.combine_mode
        self.adapt_layout = self.uses_adapted_layout(config)
        world = config.world_size
        self.route_id_base = rank * config.experts_per_rank if self.mode == "latency" else 0
        for enum, name, val in (
            (ep.MoEMode, "mode", self.mode),
            (ep.DispatchLayout, "layout", self.layout),
            (ep.CombineMode, "combine_mode", self.combine_mode_name),
        ):
            if not hasattr(enum, val.upper()):
                raise RuntimeError(f"Installed MSCCL++ EP does not expose {name}={val}")

        self.group = mscclpp.CommGroup(torch_group=dist.distributed_c10d._get_default_group())
        if self.group.nranks_per_ipc_domain != world:
            raise RuntimeError(
                f"MSCCL++ EP requires one IPC/MNNVL domain ({self.group.nranks_per_ipc_domain}/{world} ranks)"
            )
        self.comm = ep.MoECommunicator(
            ep.MoECommunicatorConfig(
                comm=self.group,
                num_experts=config.num_experts,
                hidden_size=config.hidden,
                topk=config.top_k,
                max_tokens_per_rank=inputs.shape[0],
                device=inputs.device,
                mode=getattr(ep.MoEMode, self.mode.upper()),
                output_layout=getattr(ep.DispatchLayout, self.layout.upper()),
                combine_mode=getattr(ep.CombineMode, self.combine_mode_name.upper()),
            )
        )
        if not self.comm.is_available():
            raise RuntimeError(f"MSCCL++ {self.mode} EP is unavailable for this configuration/topology")
        self.comm.initialize()
        self.x, self.ids, self.weights, self.recv, self.output = inputs, topk_ids, topk_weights, recv, output
        self.combine_buffer = expert_output
        self.route_valid_rows = self.num_recv_tokens = None
        if self.mode == "throughput":
            if self.layout == "rank_major":
                self.prepare_counts = torch.empty(world, dtype=torch.int32, device=inputs.device)
            else:
                self.num_recv_tokens = _received_tokens(topk_ids, rank, world, config.experts_per_rank)

        multinode = config.gpus_per_node < world
        self._meta = {
            "communication_backend": "mscclpp-ep",
            "mscclpp_version": mscclpp.__version__,
            "ipc_domain_ranks": self.group.nranks_per_ipc_domain,
            "communication_transport": "cuda_ipc_mnnvl" if multinode else "cuda_ipc",
            "communication_mode": self.mode,
            "dispatch_layout": self.layout,
            "combine_mode": self.combine_mode_name,
        }

    def dispatch(self) -> tuple[Any, Any]:
        import torch

        kwargs: dict[str, Any] = {}
        if not self.adapt_layout and self.recv is not None:
            kwargs["output_buffer"] = self.recv
        if self.mode == "throughput":
            if self.prepare_handle is None:
                self.prepare_handle = self.comm.prepare(self.ids, output_count=self.prepare_counts)
            kwargs["prepare_handle"] = self.prepare_handle
        dispatched, self.handle = self.comm.dispatch(self.x, self.ids, self.weights, **kwargs)
        if self.adapt_layout:
            self.route_ids, self.route_weights = dispatched.topk_ids, dispatched.weights
            if self.route_valid_rows is None:
                if self.layout == "rank_major":
                    pos = torch.arange(dispatched.tokens.shape[1], device=self.x.device)
                    self.route_valid_rows = (pos[None, :] < dispatched.layout.num_tokens_per_rank[:, None]).flatten()
                else:
                    self.route_valid_rows = (
                        torch.arange(dispatched.tokens.shape[0], device=self.x.device) < self.num_recv_tokens
                    )
                self.combine_buffer = dispatched.combine_input_buffer
            return dispatched.tokens, None
        return dispatched.tokens, dispatched.layout.num_tokens_per_expert

    def combine(self) -> None:
        self.comm.combine(self.combine_buffer, self.handle, out=self.output)

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def close(self) -> None:
        try:
            if self.comm is not None:
                dev = getattr(self, "_device", None) or getattr(getattr(self, "x", None), "device", None)
                if dev is not None:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.synchronize(dev)
        finally:
            self.handle = self.prepare_handle = self.route_ids = self.route_weights = self.route_valid_rows = None
            self.combine_buffer = self.comm = self.group = self.x = self._device = None
