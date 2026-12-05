# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Optional fused single-kernel MegaMoE backend (``mscclpp.megamoe``)."""

from __future__ import annotations

import importlib.util
import os
import time
from typing import Any

from ..config import MoEBenchConfig
from ..results import digest_arrays, digest_strings
from .base import MoELayerBackend


def is_megamoe_available() -> bool:
    if importlib.util.find_spec("mscclpp.megamoe") is None:
        return False
    try:
        from mscclpp.megamoe import is_available

        return bool(is_available())
    except Exception:
        return False


class MegaMoELayer(MoELayerBackend):
    """Fused single-kernel adapter calling ``mscclpp.megamoe.MegaMoE`` (optional import)."""

    def __init__(self, config: MoEBenchConfig, rank: int, device: Any) -> None:
        super().__init__(config, rank, device)
        self.context = self.bootstrap = self.communicator = self.mm_config = self.layer_graph = None
        self.inputs = self.ids = self.scores = self.output = self._weights = None
        self._weight_digest: str | None = None
        self._active_tokens = config.tokens_per_rank
        self._meta: dict[str, Any] = {}

    def _import_megamoe(self):
        try:
            from mscclpp import Communicator, TcpBootstrap
            from mscclpp.megamoe import MegaMoE, MegaMoEConfig, is_available
            from mscclpp.megamoe._quantization import quantize_mxfp4, quantize_mxfp8
            from mscclpp.megamoe.jit import compile_kernel
            from mscclpp.megamoe.w4a8 import resolve_w4a8_kernel_config
        except ImportError as exc:
            raise RuntimeError("Backend 'megamoe' requires mscclpp built with MSCCLPP_BUILD_EXT_MEGAMOE=ON.") from exc
        if not is_available():
            raise RuntimeError("mscclpp.megamoe is installed but native MegaMoE support is unavailable")
        return (
            Communicator,
            TcpBootstrap,
            MegaMoE,
            MegaMoEConfig,
            quantize_mxfp4,
            quantize_mxfp8,
            compile_kernel,
            resolve_w4a8_kernel_config,
        )

    def setup(self, inputs, topk_ids, topk_weights, *, active_tokens=None, local_counts=None) -> None:
        Communicator, TcpBootstrap, MegaMoE, MegaMoEConfig, q_fp4, q_fp8, compile_k, resolve_k = self._import_megamoe()
        import torch

        cfg = self.config
        self._active_tokens = active_tokens if active_tokens is not None else inputs.shape[0]
        self.mm_config = MegaMoEConfig(
            rank=self.rank,
            world_size=cfg.world_size,
            max_tokens=inputs.shape[0],
            hidden=cfg.hidden,
            intermediate=cfg.intermediate,
            num_experts=cfg.num_experts,
            top_k=cfg.top_k,
            sm_margin=cfg.sm_margin,
            gate_up_clamp=cfg.gate_up_clamp,
            weight_dtype=cfg.weight_dtype,
            activation_dtype=cfg.activation_dtype,
            activation_scale=cfg.activation_scale,
            combine_route_weights=cfg.combine_route_weights,
        )
        # Only JIT-compile a W4A8 kernel when --w4-profile is explicitly requested;
        # otherwise pass kernel=None so MegaMoE uses its builtin AOT kernels without requiring nvcc.
        kernel = None
        if not self.mm_config.is_w8a16 and cfg.w4_profile is not None:
            kcfg = resolve_k(self.mm_config, profile_path=cfg.w4_profile or None)
            kernel = compile_k(kcfg, cache_dir=cfg.cache_dir)

        addr, port = os.environ.get("MASTER_ADDR", "127.0.0.1"), cfg.bootstrap_port or (
            int(os.environ.get("MASTER_PORT", "29500")) + 1
        )
        last_exc: Exception | None = None
        for attempt in range(cfg.bootstrap_retries):
            try:
                self.bootstrap = TcpBootstrap.create(self.rank, cfg.world_size)
                self.bootstrap.initialize(f"{addr}:{port}")
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                self.bootstrap = None
                if attempt + 1 < cfg.bootstrap_retries:
                    time.sleep(0.5 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
        self.communicator = Communicator(self.bootstrap)

        gen = torch.Generator(device=self.device).manual_seed(cfg.seed + 100_000 + self.rank)
        weights = []
        for m, k in (
            (2 * self.mm_config.intermediate, self.mm_config.hidden),
            (self.mm_config.hidden, self.mm_config.intermediate),
        ):
            vals = torch.empty(
                (self.mm_config.local_experts, m, k if self.mm_config.is_w8a16 else k // 2),
                dtype=torch.float8_e4m3fn if self.mm_config.is_w8a16 else torch.uint8,
                device=self.device,
            )
            sfs = torch.empty((self.mm_config.local_experts, m, k // 32), dtype=torch.uint8, device=self.device)
            for e in range(self.mm_config.local_experts):
                src = torch.randn((m, k), dtype=torch.float32, device=self.device, generator=gen) / (k**0.5)
                q, sf = q_fp8(src) if self.mm_config.is_w8a16 else q_fp4(src)
                vals[e].copy_(q)
                sfs[e].copy_(sf)
            weights.extend((vals, sfs))

        self.context = MegaMoE(self.mm_config, self.communicator, *weights, kernel=kernel)
        try:
            self._weight_digest = digest_strings([digest_arrays(w) for w in weights])
        except Exception:
            self._weight_digest = None
        self._weights = weights if cfg.check else None
        self.inputs = inputs[: self._active_tokens]
        if cfg.input_mode == "direct":
            direct = self.context.input_view(self._active_tokens)
            direct.copy_(self.inputs)
            self.inputs = direct
        self.ids = topk_ids[: self._active_tokens].to(torch.int32).contiguous()
        self.scores = topk_weights[: self._active_tokens].contiguous()
        self.output = torch.empty_like(self.inputs)
        self._meta = {
            "layer_backend": "megamoe",
            "implementation": "mscclpp-native-cuda-megamoe",
            "weight_dtype": cfg.weight_dtype,
            "activation_dtype": cfg.activation_dtype,
            "input_mode": cfg.input_mode,
            "cta_count": getattr(self.context, "cta_count", None),
            "workspace_bytes": getattr(self.context, "workspace_bytes", None),
            "kernel_id": getattr(self.context, "kernel_id", None),
            "kernel_config": getattr(self.context, "effective_kernel_config", None),
        }

    def refresh_input(self, inputs: Any) -> None:
        if self.config.input_mode != "direct":
            return
        active = inputs[: self._active_tokens]
        self.inputs.copy_(active) if hasattr(self.inputs, "copy_") else self.inputs.__setitem__(slice(None), active)

    def run_layer(self, inputs, topk_ids, topk_weights, *, events=None) -> Any:
        stream = None
        if hasattr(inputs, "detach"):
            import torch

            stream = torch.cuda.current_stream() if torch.cuda.is_available() else None
        # Direct-mode input staging happens outside timing (in setup() / refresh_input()),
        # matching layer-graph replay so eager and graph modes time the same workload.
        active_in = self.inputs if self.config.input_mode == "direct" else inputs[: self._active_tokens]
        self.context(active_in, self.ids, self.scores, output=self.output, stream=stream)
        return self.output

    def capture_graph(self, mode: str, batch_size: int) -> bool:
        if mode == "none":
            return False
        if mode != "layer":
            raise ValueError(f"MegaMoE supports --graph layer or none; got {mode!r}")
        import torch

        stream = torch.cuda.current_stream()
        self.layer_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.layer_graph, stream=stream):
            for _ in range(batch_size):
                self.context(self.inputs, self.ids, self.scores, output=self.output, stream=stream)
        torch.cuda.synchronize(self.device)
        return True

    def replay_graph(self) -> Any:
        self.layer_graph.replay()
        return self.output

    def reference_output(self, inputs, topk_ids, topk_weights):
        import torch
        import torch.distributed as dist
        import torch.nn.functional as F
        from mscclpp.megamoe._quantization import (
            dequantize_mxfp4,
            dequantize_mxfp8,
            quantize_fp8_static,
            quantize_mxfp8,
        )

        if self._weights is None:
            raise RuntimeError("MegaMoE weights were released; enable --check before setup")
        cfg = self.mm_config

        def _gather(t):
            if cfg.world_size == 1:
                return t, 0
            g = [None] * cfg.world_size
            dist.all_gather_object(g, t.detach().cpu())
            return torch.cat(g).to(self.device), sum(item.shape[0] for item in g[: self.rank])

        (all_x, off), (all_ids, _), (all_s, _) = (
            _gather(inputs[: self._active_tokens]),
            _gather(topk_ids[: self._active_tokens].to(torch.int32)),
            _gather(topk_weights[: self._active_tokens]),
        )
        partial = torch.zeros((all_x.shape[0], cfg.top_k, cfg.hidden), device=self.device, dtype=torch.float32)
        fc1, fc1_sf, fc2, fc2_sf = self._weights
        for e in range(cfg.local_experts):
            tok, slot = torch.where(all_ids == self.rank * cfg.local_experts + e)
            if not tok.numel():
                continue
            dq = (
                (lambda w, sf: dequantize_mxfp8(w, sf, dtype=torch.bfloat16).float())
                if cfg.is_w8a16
                else (lambda w, sf: dequantize_mxfp4(w, sf, dtype=torch.float32))
            )
            w1, w2 = dq(fc1[e], fc1_sf[e]), dq(fc2[e], fc2_sf[e])
            if cfg.is_w8a16:
                qx, scale = all_x[tok].float(), 1.0
            elif cfg.is_static_fp8:
                qx, scale = quantize_fp8_static(all_x[tok].float(), cfg.activation_scale).float(), cfg.activation_scale
            else:
                qx, scale = dequantize_mxfp8(*quantize_mxfp8(all_x[tok].float()), dtype=torch.float32), 1.0
            gate, up = ((qx @ w1.T) * scale).chunk(2, dim=-1)
            if cfg.gate_up_clamp >= 0:
                gate, up = gate.clamp(max=cfg.gate_up_clamp), up.clamp(-cfg.gate_up_clamp, cfg.gate_up_clamp)
            h, sc = F.silu(gate) * up, all_s[tok, slot, None]
            if cfg.is_w8a16:
                h = (h if cfg.combine_route_weights else h * sc).to(torch.bfloat16).float()
                res = (h @ w2.T).to(torch.bfloat16).float()
                partial[tok, slot] = res * sc if cfg.combine_route_weights else res
            elif cfg.is_static_fp8:
                res = quantize_fp8_static(h, cfg.activation_scale).float() @ w2.T
                partial[tok, slot] = (
                    quantize_fp8_static(res, 1.0).float() * sc
                    if cfg.combine_route_weights
                    else quantize_fp8_static(res * sc, 1.0).float()
                )
            else:
                res = dequantize_mxfp8(*quantize_mxfp8(h), dtype=torch.float32) @ w2.T
                partial[tok, slot] = (
                    res.to(torch.bfloat16).float() * sc
                    if cfg.combine_route_weights
                    else (res * sc).to(torch.bfloat16).float()
                )
        host = partial.cpu()
        if cfg.world_size > 1:
            dist.all_reduce(host)
        local_sum = host[off : off + self._active_tokens].sum(dim=1) * (
            cfg.activation_scale if cfg.is_static_fp8 else 1.0
        )
        return local_sum.to(self.device, torch.bfloat16), None

    def weight_sha256(self) -> str | None:
        return self._weight_digest

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def close(self) -> None:
        if self.context is not None:
            if hasattr(self.inputs, "detach"):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize(self.device)
            if self.bootstrap is not None:
                self.bootstrap.barrier()
            self.layer_graph = self.context = self.communicator = self.bootstrap = self._weights = None
