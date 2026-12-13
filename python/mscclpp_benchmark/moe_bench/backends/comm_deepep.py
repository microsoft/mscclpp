# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Optional DeepEP V2.5 (deepseek-ai/DeepEP EPBuffer) communication adapter."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

from ..config import MoEBenchConfig
from ..reference import quantize_fp8_static, quantize_mxfp8_e8m0


def _import_deepep():
    try:
        import deep_ep
    except ImportError as exc:
        raise RuntimeError("deepep requires optional 'deep_ep' (deepseek-ai/DeepEP); not needed for MSCCL++.") from exc
    return deep_ep


class DeepEPComm:
    """DeepEP V2.5 ``deep_ep.EPBuffer`` adapter (rank_major / expert_major, BF16 / FP8 / MXFP8)."""

    adapt_layout: bool = True
    route_id_base: int = 0
    route_ids: Any = None
    route_weights: Any = None
    route_valid_rows: Any = None
    combine_buffer: Any = None
    last_quant: Any = None
    last_output: Any = None

    combine_applies_weights: bool = False

    def __init__(self) -> None:
        self.buffer = self.handle = self._deep_ep = self._nccl_group = None
        self._owned_nccl_group: bool = False
        self._config: MoEBenchConfig | None = None
        self._device = None
        self.x = self.ids = self.weights = self.output = self.dispatch_x = None
        self._raw_route_weights: Any = None
        self._cached_expanded_route_ids: Any = None
        self.do_expand: bool = False
        self.allow_multiple_reduction: int = 1
        self.num_sms: int = 0
        self._use_cached_dispatch: bool = False
        self._meta: dict[str, Any] = {}

    def uses_adapted_layout(self, config: MoEBenchConfig) -> bool:
        return True

    @staticmethod
    def _update_inplace(existing: Any, new_val: Any) -> Any:
        if isinstance(new_val, tuple):
            if isinstance(existing, tuple) and len(existing) == len(new_val):
                return tuple(DeepEPComm._update_inplace(e, n) for e, n in zip(existing, new_val))
            return new_val
        if (
            existing is not None
            and hasattr(existing, "copy_")
            and getattr(existing, "shape", None) == getattr(new_val, "shape", None)
            and getattr(existing, "dtype", None) == getattr(new_val, "dtype", None)
        ):
            existing.copy_(new_val)
            return existing
        return new_val

    def _prepare_dispatch_input(self, inputs: Any) -> Any:
        import torch

        assert self._config is not None
        dtype = self._config.dispatch_dtype
        if dtype == "bf16":
            return inputs
        if dtype in ("fp8_e4m3_static", "fp8_e4m3") and not self.do_expand:
            return self._update_inplace(self.dispatch_x, quantize_fp8_static(inputs, self._config.fp8_scale))
        if dtype == "fp8_e4m3":
            from deep_ep.utils.math import per_token_cast_to_fp8

            return self._update_inplace(self.dispatch_x, per_token_cast_to_fp8(inputs))
        if dtype == "mxfp8_e4m3":
            if self._config.hidden % 128 != 0:
                raise ValueError("DeepEP packed MXFP8 scale factors require hidden to be a multiple of 128")
            x_fp8, e8m0 = quantize_mxfp8_e8m0(inputs)
            sf_packed = e8m0.contiguous().view(torch.int32)
            return self._update_inplace(self.dispatch_x, (x_fp8, sf_packed))
        raise ValueError(f"Unsupported DeepEP dispatch_dtype={dtype!r}")

    def refresh_input(self, inputs: Any) -> None:
        self.x = inputs
        self.dispatch_x = self._prepare_dispatch_input(inputs)

    def setup(self, config, rank, inputs, topk_ids, topk_weights, recv, expert_output, output) -> None:
        deep_ep = _import_deepep()
        import torch
        import torch.distributed as dist

        self._deep_ep = deep_ep
        self._config = config
        self._device = getattr(inputs, "device", None)
        self.x, self.ids, self.weights, self.output = inputs, topk_ids, topk_weights, output
        self.adapt_layout = True
        self.route_id_base = 0
        self.do_expand = config.effective_layout == "expert_major"
        self.allow_multiple_reduction = int(config.combine_mode != "direct_send")
        self.num_sms = int(config.comm_blocks) if config.comm_blocks is not None else 0
        use_fp8_dispatch = config.dispatch_dtype != "bf16"

        if config.graph == "layer" and os.environ.get("EP_DISABLE_GIN", "1") != "1":
            raise ValueError(
                "deepep --graph layer requires EP_DISABLE_GIN=1 (NVLink/MNNVL path; "
                "GIN/RDMA is not CUDA-graph capturable)"
            )
        os.environ.setdefault("EP_DISABLE_GIN", "1")
        if dist.is_initialized() and str(dist.get_backend(dist.group.WORLD)).lower() == "nccl":
            group = dist.group.WORLD
            self._owned_nccl_group = False
        else:
            group = dist.new_group(backend="nccl")
            self._owned_nccl_group = True
        self._nccl_group = group
        dev_idx = self._device.index if self._device.index is not None else torch.cuda.current_device()
        dist.barrier(group=group, device_ids=[dev_idx])

        self.buffer = deep_ep.EPBuffer(
            group,
            num_max_tokens_per_rank=inputs.shape[0],
            hidden=config.hidden,
            num_topk=config.top_k,
            use_fp8_dispatch=use_fp8_dispatch,
            allow_hybrid_mode=0,
            allow_multiple_reduction=self.allow_multiple_reduction,
            explicitly_destroy=True,
        )
        self.dispatch_x = self._prepare_dispatch_input(inputs)
        self.handle = None
        self.route_valid_rows = self.last_quant = self.last_output = self._cached_expanded_route_ids = None
        self._use_cached_dispatch = config.graph == "layer" or config.compute == "none"

        self._meta = {
            "communication_backend": "deepep",
            "algorithm": "EPBuffer",
            "communication_mode": config.comm_mode,
            "dispatch_layout": config.effective_layout,
            "combine_mode": config.combine_mode,
            "dispatch_dtype": config.dispatch_dtype,
            "combine_dtype": config.combine_dtype,
            "comm_blocks": config.comm_blocks,
            "num_sms": self.num_sms,
        }

    def dispatch(self) -> tuple[Any, Any]:
        import torch

        assert self._config is not None
        cached_call = self._use_cached_dispatch and self.handle is not None
        if cached_call:
            recv_x, recv_topk_idx, recv_topk_weights, self.handle, _ = self.buffer.dispatch(
                x=self.dispatch_x,
                topk_weights=self.weights,
                handle=self.handle,
                num_experts=self._config.num_experts,
                num_max_tokens_per_rank=self.x.shape[0],
                do_expand=self.do_expand,
                do_zero_padding=self.do_expand,
                num_sms=self.num_sms,
            )
        else:
            recv_x, recv_topk_idx, recv_topk_weights, self.handle, _ = self.buffer.dispatch(
                x=self.dispatch_x,
                topk_idx=self.ids,
                topk_weights=self.weights,
                num_experts=self._config.num_experts,
                num_max_tokens_per_rank=self.x.shape[0],
                do_cpu_sync=True,
                do_expand=self.do_expand,
                do_zero_padding=self.do_expand,
                num_sms=self.num_sms,
            )

        if isinstance(recv_x, (tuple, list)):
            tokens, scales = recv_x[0], recv_x[1]
        else:
            tokens, scales = recv_x, None

        dtype = self._config.dispatch_dtype
        if dtype == "bf16":
            self.last_quant = None
        elif dtype in ("fp8_e4m3_static", "fp8_e4m3") and not self.do_expand:
            self.last_quant = SimpleNamespace(
                scale=float(self._config.fp8_scale), block_scales=None, combine_format=None
            )
        elif dtype == "mxfp8_e4m3" and scales is not None:
            self.last_quant = SimpleNamespace(scale=None, block_scales=scales.view(torch.uint8), combine_format=None)
        else:
            self.last_quant = SimpleNamespace(scale=None, block_scales=scales, combine_format=None)

        if recv_topk_idx is not None:
            self.route_ids = recv_topk_idx
        elif self.do_expand:
            if cached_call and self._cached_expanded_route_ids is not None:
                self.route_ids = self._cached_expanded_route_ids
            else:
                self.route_ids = self._build_expanded_route_ids(tokens.shape[0])
                if self._use_cached_dispatch:
                    self._cached_expanded_route_ids = self.route_ids
        if recv_topk_weights is not None:
            self._raw_route_weights = recv_topk_weights
            if len(recv_topk_weights.shape) == 1:
                self.route_weights = recv_topk_weights.reshape(-1, 1)
            else:
                self.route_weights = recv_topk_weights
        if self.combine_buffer is None:
            self.combine_buffer = torch.empty(tokens.shape, dtype=torch.bfloat16, device=self.x.device)
        if (
            not self.do_expand
            and self.route_valid_rows is None
            and hasattr(self.handle, "psum_num_recv_tokens_per_scaleup_rank")
        ):
            num_recv = int(self.handle.psum_num_recv_tokens_per_scaleup_rank[-1].item())
            self.route_valid_rows = torch.arange(tokens.shape[0], device=self.x.device) < num_recv
        return tokens, None

    def _build_expanded_route_ids(self, rows: int) -> Any:
        import torch

        if hasattr(self.handle, "psum_num_recv_tokens_per_expert"):
            ids = torch.full((rows, 1), -1, dtype=torch.int64, device=self.x.device)
            prev = 0
            for e, end in enumerate(int(v) for v in self.handle.psum_num_recv_tokens_per_expert.tolist()):
                if end > prev:
                    ids[prev:end, 0] = e
                prev = end
            return ids
        if hasattr(self.handle, "num_recv_tokens_per_expert"):
            ids = torch.full((rows, 1), -1, dtype=torch.int64, device=self.x.device)
            offset = 0
            for e, cnt in enumerate(int(v) for v in self.handle.num_recv_tokens_per_expert.tolist()):
                if cnt > 0:
                    ids[offset : offset + cnt, 0] = e
                offset += cnt
            return ids
        return torch.zeros((rows, 1), dtype=torch.int64, device=self.x.device)

    def combine(self) -> Any:
        res = self.buffer.combine(
            x=self.combine_buffer,
            topk_weights=None if (self.do_expand and not self.allow_multiple_reduction) else self._raw_route_weights,
            handle=self.handle,
            num_sms=self.num_sms,
        )
        out = res[0] if isinstance(res, (tuple, list)) else res
        if out is not None:
            self.last_output = out
        return self.last_output

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def close(self) -> None:
        try:
            if self.buffer is not None:
                if self._device is not None:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.synchronize(self._device)
                self.buffer.destroy()
            if self._deep_ep is not None and hasattr(self._deep_ep, "destroy_all_managed_nccl_comm"):
                self._deep_ep.destroy_all_managed_nccl_comm()
            if self._owned_nccl_group and self._nccl_group is not None:
                import torch.distributed as dist

                if dist.is_initialized():
                    dist.destroy_process_group(self._nccl_group)
        finally:
            self.buffer = self.handle = self.route_ids = self.route_weights = self._raw_route_weights = None
            self._cached_expanded_route_ids = self.route_valid_rows = None
            self.combine_buffer = self.last_quant = self.last_output = self.x = self.dispatch_x = None
            self._deep_ep = self._nccl_group = self._config = self._device = None
            self._owned_nccl_group = False
