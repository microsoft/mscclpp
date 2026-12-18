# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""MSCCL++ native EP communication adapter (latency & throughput, configurable combine mode)."""

from __future__ import annotations

from typing import Any

from ..config import MoEBenchConfig
from ..quantization import quantize_mxfp8
from ..reference import quantize_fp8_block128, quantize_fp8_static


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


def _build_quant_config(config: MoEBenchConfig, ep: Any) -> Any:
    if config.dispatch_dtype == "bf16":
        return None
    combine_format = (
        ep.DispatchDataType.FP8_E4M3_STATIC if config.combine_dtype == "fp8_e4m3_static" else ep.DispatchDataType.BF16
    )
    if config.dispatch_dtype == "mxfp8_e4m3":
        return ep.QuantConfig(format=ep.DispatchDataType.MXFP8_E4M3)
    if config.dispatch_dtype == "fp8_e4m3_static" or (
        config.dispatch_dtype == "fp8_e4m3"
        and config.comm_mode == "latency"
        and config.effective_layout == "rank_major"
    ):
        input_mode = (
            ep.QuantConfig.InputMode.PREQUANTIZED
            if config.fp8_input_mode == "prequantized"
            else ep.QuantConfig.InputMode.QUANTIZE
        )
        return ep.QuantConfig(
            format=ep.DispatchDataType.FP8_E4M3_STATIC,
            scale=float(config.fp8_scale),
            input_mode=input_mode,
            combine_format=combine_format,
        )
    return ep.QuantConfig(format=ep.DispatchDataType.FP8_E4M3)


class MscclppEPComm:
    """MSCCL++ ``mscclpp.ep.MoECommunicator`` adapter with configurable ``combine_mode``."""

    adapt_layout: bool = False
    route_id_base: int = 0
    route_ids: Any = None
    route_weights: Any = None
    route_valid_rows: Any = None
    combine_buffer: Any = None
    last_quant: Any = None

    def __init__(self) -> None:
        self.comm = self.group = self.handle = self.prepare_handle = self.prepare_counts = None
        self.x = self.dispatch_input = self.dispatch_quant = self.quant = self._ep = self._device = None
        self._config: MoEBenchConfig | None = None
        self._meta: dict[str, Any] = {}

    def uses_adapted_layout(self, config: MoEBenchConfig) -> bool:
        return config.effective_layout != "expert_major"

    @staticmethod
    def _update_inplace(existing: Any, new_val: Any) -> Any:
        if (
            existing is not None
            and hasattr(existing, "copy_")
            and getattr(existing, "shape", None) == getattr(new_val, "shape", None)
            and getattr(existing, "dtype", None) == getattr(new_val, "dtype", None)
        ):
            existing.copy_(new_val)
            return existing
        return new_val

    def _prepare_dispatch_input(self, inputs: Any) -> None:
        if self.quant is None or self._ep is None or self._config is None:
            self.dispatch_input = inputs
            self.dispatch_quant = None
            return
        ep = self._ep
        throughput_formats = (ep.DispatchDataType.FP8_E4M3, ep.DispatchDataType.MXFP8_E4M3)
        if self.mode == "throughput" and self.quant.format in throughput_formats:
            if self.quant.format == ep.DispatchDataType.MXFP8_E4M3:
                q_fp8, scales = quantize_mxfp8(inputs)
            else:
                if self._config.hidden % 128 != 0:
                    raise ValueError("MSCCL++ throughput FP8 dispatch requires hidden to be a multiple of 128")
                q_fp8, scales = quantize_fp8_block128(inputs)
            self.dispatch_input = self._update_inplace(self.dispatch_input, q_fp8)
            prev_scales = getattr(self.dispatch_quant, "block_scales", None)
            updated_scales = self._update_inplace(prev_scales, scales)
            if self.dispatch_quant is None or updated_scales is not prev_scales:
                self.dispatch_quant = ep.QuantConfig(
                    format=self.quant.format,
                    block_scales=updated_scales,
                )
        elif (
            self.quant.format == ep.DispatchDataType.FP8_E4M3_STATIC
            and self.quant.input_mode == ep.QuantConfig.InputMode.PREQUANTIZED
        ):
            dispatch_scale = self.quant.scale[0] if isinstance(self.quant.scale, tuple) else self.quant.scale
            q_fp8 = quantize_fp8_static(inputs, dispatch_scale)
            self.dispatch_input = self._update_inplace(self.dispatch_input, q_fp8)
            self.dispatch_quant = None
        else:
            self.dispatch_input = inputs
            self.dispatch_quant = None

    def refresh_input(self, inputs: Any) -> None:
        self.x = inputs
        self._prepare_dispatch_input(inputs)

    def setup(self, config, rank, inputs, topk_ids, topk_weights, recv, expert_output, output) -> None:
        import torch
        import torch.distributed as dist
        import mscclpp
        import mscclpp.ep as ep

        self._config = config
        self._ep = ep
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

        self.quant = _build_quant_config(config, ep)
        self.group = mscclpp.CommGroup(torch_group=dist.group.WORLD)
        cross_domain = self.group.nranks_per_ipc_domain != world
        if cross_domain and not (self.mode == "latency" and self.layout == "rank_major"):
            raise RuntimeError(
                f"MSCCL++ {self.mode} {self.layout} EP requires one IPC/MNNVL domain "
                f"({self.group.nranks_per_ipc_domain}/{world} ranks)"
            )
        hierarchical_options: dict[str, Any] = {}
        if config.qps_per_peer is not None:
            hierarchical_options["qps_per_peer"] = config.qps_per_peer
        if config.n_tokens_per_chunk is not None:
            hierarchical_options["n_tokens_per_chunk"] = config.n_tokens_per_chunk
        if config.combine_inter_domain_dtype == "bf16":
            hierarchical_options["combine_inter_domain_dtype"] = torch.bfloat16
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
                quant=self.quant,
                num_blocks=config.comm_blocks,
                **hierarchical_options,
            )
        )
        if not self.comm.is_available():
            raise RuntimeError(f"MSCCL++ {self.mode} EP is unavailable for this configuration/topology")
        self.comm.initialize()
        self.x, self.ids, self.weights, self.recv, self.output = inputs, topk_ids, topk_weights, recv, output
        self.combine_buffer = expert_output
        self.route_valid_rows = self.num_recv_tokens = self.last_quant = None
        self._prepare_dispatch_input(inputs)
        if self.mode == "throughput":
            if self.layout == "rank_major":
                self.prepare_counts = torch.empty(world, dtype=torch.int32, device=inputs.device)
            else:
                self.num_recv_tokens = _received_tokens(topk_ids, rank, world, config.experts_per_rank)

        multinode = config.gpus_per_node < world
        transport = "cuda_ipc_gpunetio" if cross_domain else ("cuda_ipc_mnnvl" if multinode else "cuda_ipc")
        self._meta = {
            "communication_backend": "mscclpp-ep",
            "mscclpp_version": mscclpp.__version__,
            "ipc_domain_ranks": self.group.nranks_per_ipc_domain,
            "communication_transport": transport,
            "communication_mode": self.mode,
            "dispatch_layout": self.layout,
            "combine_mode": self.combine_mode_name,
            "dispatch_dtype": config.dispatch_dtype,
            "combine_dtype": config.combine_dtype,
            "combine_inter_domain_dtype": config.combine_inter_domain_dtype,
            "fp8_input_mode": config.fp8_input_mode,
            "comm_blocks": config.comm_blocks,
            "qps_per_peer": config.qps_per_peer,
            "n_tokens_per_chunk": config.n_tokens_per_chunk,
        }
        if getattr(self.comm, "num_blocks", None) is not None:
            self._meta["num_blocks"] = self.comm.num_blocks

    def dispatch(self) -> tuple[Any, Any]:
        import torch

        kwargs: dict[str, Any] = {}
        if self.dispatch_quant is not None:
            kwargs["quant"] = self.dispatch_quant
        if not self.adapt_layout:
            if self.recv is not None:
                kwargs["output_buffer"] = self.recv
            elif hasattr(self.comm, "get_dispatch_output_buffer"):
                kwargs["output_buffer"] = self.comm.get_dispatch_output_buffer()
        if self.mode == "throughput":
            if self.prepare_handle is None:
                self.prepare_handle = self.comm.prepare(self.ids, output_count=self.prepare_counts)
            kwargs["prepare_handle"] = self.prepare_handle
        dispatched, self.handle = self.comm.dispatch(self.dispatch_input, self.ids, self.weights, **kwargs)
        self.last_quant = getattr(dispatched, "quant", None)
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
            self.combine_buffer = self.comm = self.group = self.x = self.dispatch_input = self.dispatch_quant = None
            self.quant = self.last_quant = self._ep = self._device = self._config = None
