# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Optional NVIDIA NCCL-EP communication adapter (latency & throughput)."""

from __future__ import annotations

from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace
from typing import Any

from ..config import MoEBenchConfig


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _import_nccl_ep(config: MoEBenchConfig):
    try:
        import nccl.core as core
        import nccl.ep as ep
    except ImportError as exc:
        raise RuntimeError(
            "nccl-ep requires optional 'nccl.core' and 'nccl.ep' (nccl-extensions); not needed for MSCCL++."
        ) from exc
    mode, layout = config.comm_mode, config.effective_layout
    algo = (
        ep.Algorithm.LOW_LATENCY
        if mode == "latency"
        else getattr(ep.Algorithm, "THROUGHPUT", getattr(ep.Algorithm, "HIGH_THROUGHPUT", None))
    )
    if algo is None:
        raise RuntimeError("Installed nccl-ep does not expose a throughput algorithm")
    native_layout = "FLAT" if layout == "token_major" else layout.upper()
    if not hasattr(ep.Layout, native_layout):
        raise RuntimeError(f"Installed nccl-ep does not expose Layout.{native_layout}")
    if (mode == "throughput" or layout != "expert_major") and not hasattr(ep, "ExpertIdKind"):
        raise RuntimeError("Installed nccl-ep lacks explicit ExpertIdKind numbering")
    return core, ep, algo, native_layout


class NcclEPComm:
    """NCCL-EP native latency / throughput adapter using torch.distributed bootstrap."""

    adapt_layout: bool = False
    route_id_base: int = 0
    route_ids: Any = None
    route_weights: Any = None
    route_valid_rows: Any = None
    combine_buffer: Any = None
    last_quant: Any = None

    def __init__(self) -> None:
        self._resources: ExitStack | None = None
        self._meta: dict[str, Any] = {}

    def uses_adapted_layout(self, config: MoEBenchConfig) -> bool:
        return config.comm_mode == "throughput" or config.effective_layout == "rank_major"

    def setup(self, config, rank, inputs, topk_ids, topk_weights, recv, expert_output, output) -> None:
        import torch
        import torch.distributed as dist

        core, ep, algo, native_layout = _import_nccl_ep(config)
        world, tokens = config.world_size, inputs.shape[0]
        self.mode, self.layout_name = config.comm_mode, config.effective_layout
        throughput = self.mode == "throughput"
        use_fp8 = config.dispatch_dtype == "fp8_e4m3"
        if use_fp8 and config.hidden % 512 != 0:
            raise ValueError("NCCL-EP latency FP8 requires hidden to be a multiple of 512")
        self.adapt_layout = self.uses_adapted_layout(config)
        self.route_id_base, self.route_valid_rows, self.last_quant = 0, None, None
        cap = (
            world
            * tokens
            * (min(config.top_k, config.experts_per_rank) if throughput and self.layout_name == "expert_major" else 1)
        )
        self.x, self.ids, self.weights, self.output = inputs, topk_ids, topk_weights, output
        self.counts = torch.empty(config.experts_per_rank, dtype=torch.int32, device=inputs.device)

        with ExitStack() as stack:
            uid = [core.get_unique_id() if rank == 0 else None]
            if world > 1:
                dist.broadcast_object_list(uid, src=0)
            self.comm = core.Communicator.init(nranks=world, rank=rank, unique_id=uid[0])
            stack.callback(self.comm.destroy)
            group_cfg_kwargs: dict[str, Any] = {
                "algorithm": algo,
                "num_experts": config.num_experts,
                "max_dispatch_tokens_per_rank": tokens,
                "max_recv_tokens_per_rank": cap,
                "max_token_bytes": config.hidden * 2,
                "alloc": ep.AllocConfig(),
            }
            if config.qps_per_peer is not None:
                group_cfg_kwargs["num_qp_per_rank"] = config.qps_per_peer
            self.group = ep.Group.create(self.comm, ep.GroupConfig(**group_cfg_kwargs))
            stack.callback(self.group.destroy)
            self.ids_tensor = ep.Tensor(topk_ids)
            h_layout = None
            if throughput:
                self.offsets = torch.empty_like(self.counts)
                self.total = torch.empty(1, dtype=torch.int32, device=inputs.device)
                h_layout = ep.LayoutInfo(
                    expert_counters=ep.Tensor(self.counts),
                    recv_total_counter=ep.Tensor(self.total),
                    expert_offsets=ep.Tensor(self.offsets) if self.layout_name == "expert_major" else None,
                    recv_topk_idx_kind=ep.ExpertIdKind.LOCAL,
                )
            self.handle = self.group.create_handle(
                getattr(ep.Layout, native_layout),
                self.ids_tensor,
                layout_info=h_layout,
                config=ep.HandleConfig(),
                stream=torch.cuda.current_stream().cuda_stream,
            )
            stack.callback(self.handle.destroy)
            stack.callback(torch.cuda.synchronize, inputs.device)

            if self.adapt_layout:
                shape = (cap, config.hidden) if throughput else (world, tokens, config.hidden)
                self.recv = torch.empty(
                    shape, dtype=torch.float8_e4m3fn if use_fp8 else inputs.dtype, device=inputs.device
                )
                self.combine_buffer = torch.empty(shape, dtype=inputs.dtype, device=inputs.device)
                recv_scales_t = None
                if use_fp8:
                    self.recv_scales = torch.empty(
                        (*shape[:-1], config.hidden // 128), dtype=torch.float32, device=inputs.device
                    )
                    self.last_quant = SimpleNamespace(scale=None, block_scales=self.recv_scales, combine_format=None)
                    recv_scales_t = ep.Tensor(self.recv_scales)
                if throughput and self.layout_name == "expert_major":
                    self.route_weights = torch.empty((cap, 1), dtype=torch.float32, device=inputs.device)
                    self.route_ids = torch.full((cap, 1), -1, dtype=torch.int32, device=inputs.device)
                    for e, (off, cnt) in enumerate(zip(self.offsets.cpu().tolist(), self.counts.cpu().tolist())):
                        self.route_ids[off : off + cnt] = e
                    out_ids = None
                else:
                    self.route_weights = torch.empty(
                        (*shape[:-1], config.top_k), dtype=torch.float32, device=inputs.device
                    )
                    self.route_ids = torch.full(
                        self.route_weights.shape,
                        -1,
                        dtype=torch.int64 if throughput else torch.int32,
                        device=inputs.device,
                    )
                    out_ids = ep.Tensor(self.route_ids)
                    if throughput:
                        self.route_valid_rows = torch.arange(cap, device=inputs.device) < self.total[0]
                self.dispatch_inputs = ep.DispatchInputs(tokens=ep.Tensor(inputs), topk_weights=ep.Tensor(topk_weights))
                self.dispatch_outputs = ep.DispatchOutputs(
                    tokens=ep.Tensor(self.recv),
                    topk_weights=ep.Tensor(
                        self.route_weights.view(-1)
                        if throughput and self.layout_name == "expert_major"
                        else self.route_weights
                    ),
                    topk_idx=out_ids,
                    scales=recv_scales_t,
                )
                if throughput:
                    self.layout_info = None
                else:
                    self.rank_counts = torch.empty(world, dtype=torch.int32, device=inputs.device)
                    self.layout_info = ep.LayoutInfo(
                        src_rank_counters=ep.Tensor(self.rank_counts), recv_topk_idx_kind=ep.ExpertIdKind.LOCAL
                    )
            else:
                self.combine_buffer = expert_output
                if use_fp8:
                    self.recv = torch.empty(
                        (config.experts_per_rank, world * tokens, config.hidden),
                        dtype=torch.float8_e4m3fn,
                        device=inputs.device,
                    )
                    self.recv_scales = torch.empty(
                        (config.experts_per_rank, world * tokens, config.hidden // 128),
                        dtype=torch.float32,
                        device=inputs.device,
                    )
                    self.last_quant = SimpleNamespace(scale=None, block_scales=self.recv_scales, combine_format=None)
                    self.dispatch_outputs = ep.DispatchOutputs(
                        tokens=ep.Tensor(self.recv), scales=ep.Tensor(self.recv_scales)
                    )
                else:
                    self.recv = recv
                    self.dispatch_outputs = ep.DispatchOutputs(tokens=ep.Tensor(recv))
                self.dispatch_inputs = ep.DispatchInputs(tokens=ep.Tensor(inputs))
                self.layout_info = ep.LayoutInfo(expert_counters=ep.Tensor(self.counts))
            self.dispatch_config = (
                ep.DispatchConfig(quantization_recipe=ep.DispatchQuantizationRecipe.DS_FP8E3M4)
                if use_fp8
                else ep.DispatchConfig()
            )
            self.combine_config = ep.CombineConfig()
            self.combine_inputs = ep.CombineInputs(tokens=ep.Tensor(self.combine_buffer))
            self.combine_outputs = ep.CombineOutputs(
                tokens=ep.Tensor(output), topk_weights=None if self.adapt_layout else ep.Tensor(topk_weights)
            )
            self._resources = stack.pop_all()

        self._meta = {
            "communication_backend": "nccl-ep",
            "nccl4py_version": _pkg_version("nccl4py"),
            "nccl_ep_version": _pkg_version("nccl-extensions"),
            "nccl_version": str(core.get_version().libnccl.version),
            "communication_mode": self.mode,
            "dispatch_layout": self.layout_name,
            "combine_mode": "preweighted_local_reduce" if self.adapt_layout else "weighted_topk",
            "dispatch_dtype": config.dispatch_dtype,
            "combine_dtype": config.combine_dtype,
            "qps_per_peer": config.qps_per_peer,
        }
        if hasattr(self.comm, "n_lsa_teams"):
            self._meta["lsa_teams"] = int(self.comm.n_lsa_teams)
        if hasattr(self.comm, "gin_type"):
            self._meta["gin_type"] = str(self.comm.gin_type)

    def dispatch(self) -> tuple[Any, Any]:
        import torch

        self.handle.dispatch(
            self.dispatch_inputs,
            self.dispatch_outputs,
            layout_info=self.layout_info,
            config=self.dispatch_config,
            stream=torch.cuda.current_stream().cuda_stream,
        )
        if self.layout_name == "rank_major" and self.route_valid_rows is None:
            pos = torch.arange(self.x.shape[0], device=self.x.device)
            self.route_valid_rows = (pos[None, :] < self.rank_counts[:, None]).flatten()
        return self.recv, None if self.adapt_layout else self.counts

    def combine(self) -> None:
        import torch

        self.handle.combine(
            self.combine_inputs,
            self.combine_outputs,
            config=self.combine_config,
            stream=torch.cuda.current_stream().cuda_stream,
        )

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def close(self) -> None:
        if self._resources is not None:
            self._resources.close()
            self._resources = None
