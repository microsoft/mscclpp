# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""FlashInfer CuTe-DSL MXFP8/MXFP4 SwiGLU grouped-GEMM compute backend."""

from __future__ import annotations

import contextlib
from importlib.metadata import PackageNotFoundError, version
import re
from typing import Any

from ..config import MoEBenchConfig
from ..reference import make_expert_weights, pack_swiglu_fc1

MIN_VERSIONS = {"flashinfer-python": (0, 7, 1), "nvidia-cutlass-dsl": (4, 8, 0)}


def _parse_version(text: str) -> tuple[int, ...]:
    nums = [int(part) for part in re.findall(r"\d+", text)[:3]]
    return tuple(nums + [0] * (3 - len(nums)))


def preflight_flashinfer(config: MoEBenchConfig, device: Any) -> dict[str, str]:
    """Validate optional FlashInfer/CUTLASS packages using relaxed ``>=`` bounds."""
    import torch

    found: dict[str, str] = {}
    for pkg, minimum in MIN_VERSIONS.items():
        min_s = ".".join(map(str, minimum))
        try:
            actual = version(pkg)
        except PackageNotFoundError as exc:
            raise RuntimeError(f"flashinfer requires {pkg}>={min_s}; install 'mscclpp[moe-flashinfer]'") from exc
        if _parse_version(actual) < minimum:
            raise RuntimeError(f"flashinfer requires {pkg}>={min_s}; found {actual}")
        found[pkg] = actual
    if torch.version.cuda is None or _parse_version(torch.version.cuda) < (13, 0, 0):
        raise RuntimeError(f"flashinfer MXFP8/MXFP4 requires CUDA >= 13.0; found {torch.version.cuda!r}")
    cap = torch.cuda.get_device_capability(device)
    if cap < (10, 0):
        raise RuntimeError(f"flashinfer MXFP8/MXFP4 requires Blackwell SM100+; got SM{cap[0]}{cap[1]}")
    return found


def quantize_activations(x):
    from flashinfer.quantization import mxfp8_quantize

    return mxfp8_quantize(x.contiguous(), is_sf_swizzled_layout=False, backend="cute-dsl", enable_pdl=False)


def quantize_weights(x):
    from flashinfer.quantization import mxfp4_quantize
    from flashinfer.quantization.fp4_quantization import SfLayout

    return mxfp4_quantize(x.contiguous(), backend="cute-dsl", enable_pdl=False, sfLayout=SfLayout.layout_128x4)


def make_tile_schedule(counts: list[int], device: Any):
    import torch

    slots, experts, limits, offset, token = [], [], [], 0, 0
    for expert, count in enumerate(counts):
        padded = ((count + 127) // 128) * 128
        slots.extend(range(token, token + count))
        slots.extend([-1] * (padded - count))
        experts.extend([expert] * (padded // 128))
        limits.extend([offset + count] * (padded // 128))
        token, offset = token + count, offset + padded
    return tuple(torch.tensor(v, dtype=torch.int32, device=device) for v in (slots, experts, limits, [len(experts)]))


class FlashInferCompute:
    """MXFP8/MXFP4 SwiGLU grouped-GEMM backend supporting expert-major and routed finalize."""

    def __init__(self) -> None:
        self._versions: dict[str, str] = {}
        self.counts: list[int] = []
        self.rows = 0
        self._expert_stride: int = 0
        self._autotune: bool = False
        self._dispatch_mxfp8: bool = False

    @contextlib.contextmanager
    def autotune_context(self):
        """Enable FlashInfer's autotuner during warmup when ``--autotune`` is set."""
        if not self._autotune:
            yield
            return
        try:
            from flashinfer.autotuner import autotune
        except ImportError as exc:
            raise RuntimeError(
                "FlashInfer --autotune requires flashinfer.autotuner; upgrade flashinfer-python or disable --autotune"
            ) from exc
        with autotune(tune_mode=True):
            yield

    def setup(self, config: MoEBenchConfig, rank: int, counts: list[int], device: Any) -> None:
        import torch
        from flashinfer.fused_moe import ActivationType
        from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
            blockscaled_contiguous_gather_grouped_gemm_act_fusion,
        )
        from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion import (
            blockscaled_contiguous_grouped_gemm_finalize_fusion,
        )

        self._versions = preflight_flashinfer(config, device)
        self._autotune = bool(config.autotune)
        self._dispatch_mxfp8 = config.dispatch_dtype == "mxfp8_e4m3"
        self.counts, self.hidden, self.inter = list(counts), config.hidden, config.intermediate
        self.rows = sum(self.counts)
        self._expert_stride = config.world_size * config.capacity_tokens
        self.indices = torch.tensor(
            [e * self._expert_stride + r for e, c in enumerate(self.counts) for r in range(c)],
            device=device,
            dtype=torch.int64,
        )
        self.schedule = make_tile_schedule(self.counts, device)

        self.weights, self.scales = [], []
        for n, k in ((2 * self.inter, self.hidden), (self.hidden, self.inter)):
            self.weights.append(torch.empty((len(self.counts), n, k // 2), dtype=torch.uint8, device=device))
            self.scales.append(torch.empty((len(self.counts), n, k // 32), dtype=torch.uint8, device=device))
        for e in range(len(self.counts)):
            gate, up, down = make_expert_weights(
                self.hidden, self.inter, rank * len(self.counts) + e, config.seed, device
            )
            first = pack_swiglu_fc1(gate, up)
            for proj, mat in enumerate((first, down.T)):
                q, sf = quantize_weights(mat)
                self.weights[proj][e].copy_(q)
                self.scales[proj][e].copy_(sf.reshape_as(self.scales[proj][e]))
                del q, sf
            del gate, up, down, first

        self.fc1 = blockscaled_contiguous_gather_grouped_gemm_act_fusion
        self.fc2 = blockscaled_contiguous_grouped_gemm_finalize_fusion
        self.fc1_act = {
            "activation_type": ActivationType.Swiglu.value,
            "swiglu_alpha": 1.0,
            "swiglu_beta": 0.0,
            "swiglu_limit": torch.finfo(torch.float32).max,
        }
        padded = self.schedule[0].numel()
        self.packed = torch.empty((self.rows, self.hidden), dtype=torch.bfloat16, device=device)
        self.result = torch.empty_like(self.packed)
        self.activation = torch.empty((padded, self.inter), dtype=torch.float8_e4m3fn, device=device)
        self.activation_scales = torch.empty((padded * self.inter // 32,), dtype=torch.uint8, device=device)
        self.alpha = torch.ones(len(self.counts), device=device)
        self.unit_weights = torch.ones((self.rows, 1), device=device)
        self.routed_slots = torch.full_like(self.schedule[0], -1)
        self.slot_positions = torch.nonzero(self.schedule[0] >= 0).flatten()
        self.common = {
            "a_dtype": "float8_e4m3fn",
            "b_dtype": "float4_e2m1fn",
            "sf_dtype": "float8_e8m0fnu",
            "sf_vec_size": 32,
            "mma_tiler_mn": (128, 128),
            "cluster_shape_mn": (1, 1),
            "enable_pdl": False,
        }

    def compute(self, tokens: Any, out: Any) -> Any:
        import torch

        if not self.rows:
            # Idle receiver: skip zeroing capacity-sized output buffer (~1.75 GiB/iter saved).
            return out
        if getattr(tokens, "ndim", 0) == 3 and tokens.shape[1] != self._expert_stride:
            raise ValueError(
                f"Expert-major receive buffer stride {tokens.shape[1]} does not match initialized stride {self._expert_stride}"
            )
        torch.index_select(tokens.view(-1, self.hidden), 0, self.indices, out=self.packed)
        self.result.zero_()
        self._run_gemms(self.schedule[0], self.unit_weights, self.result)
        out.view(-1, self.hidden).index_copy_(0, self.indices, self.result)
        return out

    def compute_routed(self, tokens: Any, routes: Any, weights: Any, out: Any, scales: Any = None) -> Any:
        """Run routed FC1/FC2 on native-layout rows; ``scales`` marks ``tokens`` as already MXFP8.

        With ``scales`` (E8M0, one per 32 hidden elements, row-major per token), ``tokens`` are the MXFP8 rows
        dispatch delivered: FC1 gathers each route's row from them by route index, without requantizing.
        """
        import torch

        if not self.rows:
            return out
        out.zero_()
        self.routed_slots.index_copy_(0, self.slot_positions, routes.to(torch.int32))
        if scales is not None:
            self._run_gemms(self.routed_slots, weights, out, mxfp8=(tokens, scales.reshape(-1)), topk=weights.shape[1])
            return out
        torch.index_select(tokens, 0, routes // weights.shape[1], out=self.packed)
        self._run_gemms(self.routed_slots, weights, out)
        return out

    def _run_gemms(self, fc2_slots: Any, final_scales: Any, out: Any, mxfp8: Any = None, topk: int = 1) -> None:
        slots, experts, limits, tiles = self.schedule
        if mxfp8 is None:
            # Pass quantizer outputs directly to FC1 (no redundant D2D copies into shadow buffers).
            qx, sx = quantize_activations(self.packed)
        else:
            # FC1 gathers MXFP8 rows by route index (token * topk + slot), the same mapping FC2 finalizes with.
            (qx, sx), slots = mxfp8, fc2_slots
        self.fc1(
            qx,
            self.weights[0],
            sx,
            self.scales[0],
            self.alpha,
            experts,
            limits,
            slots,
            tiles,
            out=self.activation,
            out_scale=self.activation_scales,
            topk=topk,
            c_dtype="float8_e4m3fn",
            quantize_output=True,
            **self.fc1_act,
            **self.common,
        )
        self.fc2(
            self.activation,
            self.weights[1],
            self.activation_scales,
            self.scales[1],
            self.alpha,
            experts,
            tiles,
            limits,
            fc2_slots,
            final_scales,
            out=out,
            **self.common,
        )

    def metadata(self, *, routed: bool = False) -> dict[str, Any]:
        return {
            "compute_backend": "flashinfer",
            "compute_implementation": "cute_native_mxfp8_mxfp4",
            "compute_dependency_versions": dict(self._versions),
            "autotune": self._autotune,
            "compute_output_layout": "bf16_native_routed_weighted" if routed else "bf16_expert_major_unweighted",
            "compute_routing": (
                "fc2_fused_finalize_bf16_atomic" if routed else "topk1_unit_weights_per_compact_expert_slot"
            ),
            "weight_quantization_timed": False,
            "initial_activation_quantization_timed": True,
            "activation_source": "dispatch_mxfp8" if self._dispatch_mxfp8 else "bf16_quantized_in_compute",
        }

    def close(self) -> None:
        self.weights, self.scales = [], []
