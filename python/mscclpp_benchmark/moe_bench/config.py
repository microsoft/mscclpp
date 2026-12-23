# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Configuration dataclass, validation, and CLI parsing for the unified MoE benchmark."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math

ROUTING_PRESETS = (
    "balanced",
    "zipf",
    "zipf_skewed",
    "hot_experts",
    "lognormal",
    "hot_last_rank",
    "idle_half",
    "local_heavy",
    "remote_heavy",
    "intra_node_heavy",
    "cross_node_heavy",
)
EXPERT_PLACEMENTS = ("default", "balanced", "replicated")
SUPPORTED_UNFUSED_LAYOUTS = {
    "mscclpp-ep": {"latency": ("expert_major", "rank_major"), "throughput": ("token_major", "rank_major")},
    "nccl-ep": {"latency": ("expert_major", "rank_major"), "throughput": ("token_major", "expert_major")},
    "deepep": {"latency": ("rank_major", "expert_major"), "throughput": ("rank_major", "expert_major")},
}
DISPATCH_DTYPES = ("bf16", "fp8_e4m3", "fp8_e4m3_static", "mxfp8_e4m3")
COMBINE_DTYPES = ("bf16", "fp8_e4m3_static")
COMBINE_INTER_DOMAIN_DTYPES = ("fp32", "bf16")
FP8_INPUT_MODES = ("quantize", "prequantized")


def parse_comm_blocks(raw: str | int | tuple[int, int] | None) -> int | tuple[int, int] | None:
    """Parse ``--comm-blocks`` value ('N' or 'D,C') into int, (D, C) tuple, or None."""
    if raw is None:
        return None
    if type(raw) is int:
        if raw < 1:
            raise ValueError(f"--comm-blocks must be positive; got {raw!r}")
        return raw
    if isinstance(raw, tuple) and len(raw) == 2 and all(type(v) is int and v >= 1 for v in raw):
        return raw
    if not isinstance(raw, str):
        raise ValueError(f"--comm-blocks must be 'N' or 'D,C'; got {raw!r}")
    text = raw.strip()
    if not text:
        raise ValueError("--comm-blocks must be 'N' or 'D,C'; got empty string")
    parts = [part.strip() for part in text.split(",")]
    if len(parts) not in (1, 2):
        raise ValueError(f"--comm-blocks must be 'N' or 'D,C'; got {raw!r}")
    try:
        vals = [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"--comm-blocks entries must be positive integers; got {raw!r}") from exc
    if any(v < 1 for v in vals):
        raise ValueError(f"--comm-blocks entries must be positive integers; got {raw!r}")
    return vals[0] if len(vals) == 1 else (vals[0], vals[1])


@dataclass(frozen=True)
class MoEBenchConfig:
    """Validated benchmark configuration shared across all MoE layer backends."""

    backend: str = "unfused"
    world_size: int = 1
    gpus_per_node: int = 1
    tokens_per_rank: int = 128
    hidden: int = 4096
    intermediate: int = 4608
    experts_per_rank: int = 16
    top_k: int = 8
    routing: str = "balanced"
    volume: str = "uniform"
    expert_placement: str = "default"
    placement_noise: float = 0.15
    replica_fraction: float = 0.5
    zipf_alpha: float = 1.2
    lognormal_sigma: float = 0.85
    hot_mass: float = 0.8
    local_fraction: float = 0.8
    frame: int = 0
    comm: str = "mscclpp-ep"
    comm_mode: str = "latency"
    layout: str | None = None
    combine_mode: str = "rank_local_reduce"
    dispatch_dtype: str = "bf16"
    combine_dtype: str = "bf16"
    combine_inter_domain_dtype: str = "fp32"
    fp8_scale: float = 1.0
    fp8_input_mode: str = "quantize"
    comm_blocks: int | tuple[int, int] | None = None
    qps_per_peer: int | None = None
    n_tokens_per_chunk: int | None = None
    compute: str = "flashinfer"
    activation_dtype: str = "mxfp8"
    weight_dtype: str = "mxfp4"
    sm_margin: int = 32
    gate_up_clamp: float = -1.0
    input_mode: str = "staged"
    combine_route_weights: bool = False
    swiglu_bf16_round: bool = False
    mxfp8_quant_fast_math: bool = False
    activation_scale: float | None = None
    cache_dir: str | None = None
    moe_profile: str | None = None
    moe_profile_out: str | None = None
    trace_out: str | None = None
    bootstrap_port: int | None = None
    bootstrap_retries: int = 3
    autotune: bool = False
    graph: str = "layer"
    graph_batch: int = 10
    graph_timing: str = "isolated"
    warmup: int = 10
    iterations: int = 50
    seed: int = 42
    profile_kernels: bool = False
    flush_l2: bool = False
    check: bool = False
    rtol: float | None = None
    atol: float | None = None
    json_output: str | None = None

    @property
    def num_experts(self) -> int:
        return self.experts_per_rank * self.world_size

    @property
    def capacity_tokens(self) -> int:
        delta = (
            max(1, self.tokens_per_rank // 4)
            if (self.volume == "ragged" and self.tokens_per_rank > 1 and self.world_size >= 2)
            else 0
        )
        return self.tokens_per_rank + delta

    @property
    def effective_layout(self) -> str:
        if self.layout:
            return self.layout
        if self.comm == "deepep":
            return "rank_major"
        return "expert_major" if self.comm_mode == "latency" else "token_major"

    @property
    def effective_graph_batch(self) -> int:
        return self.graph_batch if self.graph == "layer" else 1

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "num_experts": self.num_experts,
            "effective_layout": self.effective_layout,
            "effective_graph_batch": self.effective_graph_batch,
        }

    def validate(self) -> None:
        for name in ("world_size", "gpus_per_node", "tokens_per_rank", "hidden", "intermediate", "experts_per_rank"):
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be a positive integer; got {val!r}")
        if self.world_size % self.gpus_per_node:
            raise ValueError(f"gpus_per_node ({self.gpus_per_node}) must divide world_size ({self.world_size})")
        if type(self.top_k) is not int or not 1 <= self.top_k <= self.num_experts:
            raise ValueError(f"top_k ({self.top_k}) must be in [1, {self.num_experts}]")
        if self.routing not in ROUTING_PRESETS or self.volume not in ("uniform", "ragged"):
            raise ValueError("Invalid routing preset or volume mode")
        if self.expert_placement not in EXPERT_PLACEMENTS:
            raise ValueError(f"expert_placement must be one of {EXPERT_PLACEMENTS}; got {self.expert_placement!r}")
        if (
            isinstance(self.placement_noise, bool)
            or not isinstance(self.placement_noise, (int, float))
            or not math.isfinite(self.placement_noise)
            or self.placement_noise < 0.0
        ):
            raise ValueError(f"placement_noise must be finite and >= 0; got {self.placement_noise!r}")
        if self.expert_placement != "default" and self.routing not in (
            "zipf",
            "zipf_skewed",
            "hot_experts",
            "lognormal",
        ):
            raise ValueError(
                f"expert_placement={self.expert_placement!r} is supported only for popularity-profile presets "
                f"(zipf, zipf_skewed, hot_experts, lognormal); got routing={self.routing!r}"
            )
        if (
            isinstance(self.replica_fraction, bool)
            or not isinstance(self.replica_fraction, (int, float))
            or not 0.0 < self.replica_fraction <= 1.0
        ):
            raise ValueError(f"replica_fraction must be in (0, 1]; got {self.replica_fraction!r}")
        if self.expert_placement == "replicated":
            if self.world_size < 2 or self.experts_per_rank < 2:
                raise ValueError("expert_placement='replicated' requires world_size >= 2 and experts_per_rank >= 2")
            if self.world_size * (self.experts_per_rank - 1) < self.top_k:
                raise ValueError("expert_placement='replicated' leaves fewer distinct experts than top_k")
        if not (
            math.isfinite(self.zipf_alpha)
            and self.zipf_alpha >= 0
            and math.isfinite(self.lognormal_sigma)
            and self.lognormal_sigma >= 0
        ):
            raise ValueError("zipf_alpha and lognormal_sigma must be finite and >= 0")
        if not (
            math.isfinite(self.hot_mass)
            and 0 < self.hot_mass < 1
            and math.isfinite(self.local_fraction)
            and 0 <= self.local_fraction <= 1
        ):
            raise ValueError("hot_mass must be in (0, 1) and local_fraction in [0, 1]")
        if (
            self.graph not in ("none", "mlp", "layer")
            or self.graph_batch < 1
            or self.graph_timing not in ("isolated", "steady-state")
        ):
            raise ValueError("Invalid graph, graph_batch, or graph_timing setting")
        if self.graph != "layer" and self.graph_timing != "isolated":
            raise ValueError("--graph-timing steady-state requires --graph layer")
        if self.flush_l2 and self.graph == "layer" and self.graph_batch != 1:
            raise ValueError("--flush-l2 with --graph layer requires --graph-batch 1")
        if self.warmup < 0 or self.iterations < 1 or self.frame < 0 or not 0 <= self.seed < 2**63:
            raise ValueError("Invalid warmup, iterations, frame, or seed")
        if type(self.bootstrap_retries) is not int or self.bootstrap_retries < 1:
            raise ValueError(f"bootstrap_retries must be a positive integer; got {self.bootstrap_retries!r}")
        if self.dispatch_dtype not in DISPATCH_DTYPES:
            raise ValueError(f"Unsupported dispatch_dtype={self.dispatch_dtype!r}; expected one of {DISPATCH_DTYPES}")
        if self.combine_dtype not in COMBINE_DTYPES:
            raise ValueError(f"Unsupported combine_dtype={self.combine_dtype!r}; expected one of {COMBINE_DTYPES}")
        if self.combine_inter_domain_dtype not in COMBINE_INTER_DOMAIN_DTYPES:
            raise ValueError(
                f"Unsupported combine_inter_domain_dtype={self.combine_inter_domain_dtype!r}; "
                f"expected one of {COMBINE_INTER_DOMAIN_DTYPES}"
            )
        if self.qps_per_peer is not None and (type(self.qps_per_peer) is not int or self.qps_per_peer < 1):
            raise ValueError(f"qps_per_peer must be a positive integer; got {self.qps_per_peer!r}")
        if self.n_tokens_per_chunk is not None and (
            type(self.n_tokens_per_chunk) is not int or not 1 <= self.n_tokens_per_chunk <= 128
        ):
            raise ValueError(f"n_tokens_per_chunk must be an integer in [1, 128]; got {self.n_tokens_per_chunk!r}")
        if (
            isinstance(self.fp8_scale, bool)
            or not isinstance(self.fp8_scale, (int, float))
            or not math.isfinite(self.fp8_scale)
            or self.fp8_scale <= 0.0
        ):
            raise ValueError(f"fp8_scale must be finite and > 0; got {self.fp8_scale!r}")
        if self.fp8_input_mode not in FP8_INPUT_MODES:
            raise ValueError(f"Unsupported fp8_input_mode={self.fp8_input_mode!r}; expected one of {FP8_INPUT_MODES}")
        if self.comm_blocks is not None:
            if type(self.comm_blocks) is int:
                if self.comm_blocks < 1:
                    raise ValueError(f"comm_blocks must be positive; got {self.comm_blocks!r}")
            elif isinstance(self.comm_blocks, tuple) and len(self.comm_blocks) == 2:
                if not all(type(v) is int and v >= 1 for v in self.comm_blocks):
                    raise ValueError(f"comm_blocks tuple entries must be positive ints; got {self.comm_blocks!r}")
            else:
                raise ValueError(f"comm_blocks must be None, a positive int, or (D, C) tuple; got {self.comm_blocks!r}")
        for name in ("rtol", "atol"):
            val = getattr(self, name)
            if val is not None and (
                isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0
            ):
                raise ValueError(f"{name} must be finite and >= 0; got {val!r}")
        if self.routing in ("hot_last_rank", "idle_half", "local_heavy", "remote_heavy") and self.world_size < 2:
            raise ValueError(f"routing={self.routing!r} requires world_size >= 2")
        if self.routing == "idle_half" and ((self.world_size + 1) // 2) * self.experts_per_rank < self.top_k:
            raise ValueError("idle_half leaves fewer receiving experts than top_k")
        if self.routing in ("intra_node_heavy", "cross_node_heavy") and self.world_size <= self.gpus_per_node:
            raise ValueError(f"routing={self.routing!r} requires multiple nodes (world_size > gpus_per_node)")

        if self.trace_out is not None and self.backend != "megamoe":
            raise ValueError("--trace-out is supported only for --backend megamoe")
        if (self.swiglu_bf16_round or self.mxfp8_quant_fast_math) and self.backend != "megamoe":
            raise ValueError("--swiglu-bf16-round and --mxfp8-quant-fast-math are supported only for --backend megamoe")
        if self.moe_profile_out is not None:
            if self.backend != "megamoe":
                raise ValueError("--moe-profile-out is supported only for --backend megamoe")
            if not self.autotune:
                raise ValueError("--moe-profile-out requires --autotune")
            if self.gate_up_clamp >= 0:
                raise ValueError("--moe-profile-out requires an unclamped activation (--gate-up-clamp < 0)")

        if self.backend == "unfused":
            if self.comm not in SUPPORTED_UNFUSED_LAYOUTS or self.comm_mode not in ("latency", "throughput"):
                raise ValueError(f"Unsupported unfused comm={self.comm!r} or comm_mode={self.comm_mode!r}")
            layout = self.effective_layout
            if layout not in SUPPORTED_UNFUSED_LAYOUTS[self.comm][self.comm_mode]:
                raise ValueError(f"{self.comm} mode={self.comm_mode} does not support layout={layout!r}")
            if self.combine_mode not in ("rank_local_reduce", "direct_send"):
                raise ValueError(f"Unsupported combine_mode={self.combine_mode!r}")
            if self.combine_mode == "direct_send" and not (
                self.comm == "deepep"
                or (self.comm == "mscclpp-ep" and self.comm_mode == "latency" and layout == "expert_major")
            ):
                raise ValueError(
                    "combine_mode='direct_send' is supported only for mscclpp-ep latency + expert_major or deepep"
                )
            if self.comm == "nccl-ep" and self.comm_mode == "throughput":
                if self.graph == "layer":
                    raise ValueError("nccl-ep throughput does not support --graph layer; use mlp or none")
                if self.capacity_tokens % 2:
                    raise ValueError(
                        f"nccl-ep throughput requires even capacity_tokens "
                        f"(got {self.capacity_tokens} for tokens_per_rank={self.tokens_per_rank}, volume={self.volume!r})"
                    )
            if self.compute not in ("flashinfer", "identity", "none"):
                raise ValueError(f"Unsupported compute={self.compute!r}")
            if self.compute in ("identity", "none") and self.autotune:
                raise ValueError(f"--autotune is not supported with --compute {self.compute}")
            if (self.dispatch_dtype != "bf16" or self.combine_dtype != "bf16") and self.compute == "flashinfer":
                raise ValueError(
                    "Non-bf16 --dispatch-dtype or --combine-dtype requires --compute none or --compute identity "
                    "(not --compute flashinfer)"
                )
            if self.comm_blocks is not None:
                if self.comm not in ("mscclpp-ep", "deepep"):
                    raise ValueError("--comm-blocks is supported only for mscclpp-ep and deepep")
                if self.comm == "deepep" and isinstance(self.comm_blocks, tuple):
                    raise ValueError("--comm-blocks for deepep must be a single integer (num_sms), not 'D,C'")
            if self.qps_per_peer is not None:
                if self.comm not in ("mscclpp-ep", "nccl-ep"):
                    raise ValueError("--qps-per-peer is supported only for mscclpp-ep and nccl-ep")
                if self.comm == "mscclpp-ep" and self.qps_per_peer > 4:
                    raise ValueError("mscclpp-ep --qps-per-peer must be in [1, 4]")
            if self.n_tokens_per_chunk is not None and self.comm != "mscclpp-ep":
                raise ValueError("--n-tokens-per-chunk is supported only for mscclpp-ep")
            if self.combine_inter_domain_dtype != "fp32":
                if self.comm != "mscclpp-ep" or self.comm_mode != "latency" or layout != "rank_major":
                    raise ValueError("--combine-inter-domain-dtype bf16 requires mscclpp-ep latency rank_major")
            if self.dispatch_dtype in ("fp8_e4m3_static", "mxfp8_e4m3"):
                if self.comm == "deepep":
                    if layout != "rank_major":
                        raise ValueError(f"deepep --dispatch-dtype {self.dispatch_dtype} requires rank_major layout")
                elif self.comm != "mscclpp-ep" or self.comm_mode != "latency" or layout != "rank_major":
                    raise ValueError(
                        f"--dispatch-dtype {self.dispatch_dtype} requires mscclpp-ep latency rank_major or deepep rank_major"
                    )
            if self.dispatch_dtype == "fp8_e4m3" and self.comm == "nccl-ep" and self.comm_mode != "latency":
                raise ValueError("nccl-ep --dispatch-dtype fp8_e4m3 requires latency mode")
            if self.combine_dtype == "fp8_e4m3_static":
                if self.comm != "mscclpp-ep" or self.comm_mode != "latency" or layout != "rank_major":
                    raise ValueError("--combine-dtype fp8_e4m3_static requires mscclpp-ep latency rank_major")
                if self.dispatch_dtype not in ("fp8_e4m3", "fp8_e4m3_static"):
                    raise ValueError(
                        "--combine-dtype fp8_e4m3_static requires --dispatch-dtype fp8_e4m3 or fp8_e4m3_static"
                    )
            if self.fp8_input_mode == "prequantized":
                valid_mscclpp = (
                    self.comm == "mscclpp-ep"
                    and self.comm_mode == "latency"
                    and layout == "rank_major"
                    and self.dispatch_dtype in ("fp8_e4m3", "fp8_e4m3_static")
                )
                valid_deepep = self.comm == "deepep" and self.dispatch_dtype != "bf16"
                if not (valid_mscclpp or valid_deepep):
                    raise ValueError(
                        "--fp8-input-mode prequantized requires mscclpp-ep latency rank_major with static FP8 dispatch "
                        "or deepep with non-bf16 dispatch"
                    )
            if self.graph == "mlp" and (
                self.comm == "deepep"
                or (
                    self.comm == "mscclpp-ep"
                    and self.comm_mode == "latency"
                    and layout == "expert_major"
                    and self.dispatch_dtype != "bf16"
                )
            ):
                raise ValueError(
                    "--graph mlp is not supported when dispatch allocates fresh receive/scale buffers per call "
                    "(deepep or mscclpp-ep latency expert_major FP8); use --graph layer or --graph none"
                )
            if self.compute == "flashinfer":
                if (self.activation_dtype, self.weight_dtype) != ("mxfp8", "mxfp4"):
                    raise ValueError("flashinfer compute requires mxfp8 activations and mxfp4 weights")
                if self.hidden % 128 or self.intermediate % 128:
                    raise ValueError("flashinfer compute requires hidden and intermediate divisible by 128")
        elif self.backend == "megamoe":
            if self.graph == "mlp":
                raise ValueError("megamoe backend does not support --graph mlp; use layer or none")
            if self.combine_mode != "rank_local_reduce":
                raise ValueError("megamoe backend does not support --combine-mode direct_send")
            if self.input_mode not in ("staged", "direct"):
                raise ValueError(f"Invalid megamoe input_mode={self.input_mode!r}; expected 'staged' or 'direct'")
            valid_pairs = (("mxfp4", "mxfp8"), ("mxfp4", "fp8_static"), ("mxfp8", "bf16"))
            if (self.weight_dtype, self.activation_dtype) not in valid_pairs:
                raise ValueError(
                    f"Unsupported megamoe dtype pair ({self.weight_dtype!r}, {self.activation_dtype!r}); "
                    f"supported: {valid_pairs}"
                )
            if self.mxfp8_quant_fast_math and self.activation_dtype != "mxfp8":
                raise ValueError("--mxfp8-quant-fast-math requires --activation-dtype mxfp8")
            if self.activation_scale is not None:
                if self.activation_dtype != "fp8_static":
                    raise ValueError("activation_scale is valid only when activation_dtype='fp8_static'")
                if (
                    isinstance(self.activation_scale, bool)
                    or not isinstance(self.activation_scale, (int, float))
                    or not math.isfinite(self.activation_scale)
                    or self.activation_scale <= 0
                ):
                    raise ValueError("activation_scale must be a finite positive number")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m mscclpp_benchmark.moe_bench",
        description="Unified MoE benchmark for expert-parallel communication and grouped-GEMM layers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--backend", default="unfused", help="Registered MoELayerBackend name")
    p.add_argument("--tokens", "--tokens-per-rank", dest="tokens_per_rank", type=int, default=128)
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--intermediate", type=int, default=4608)
    p.add_argument("--experts-per-rank", type=int, default=16)
    p.add_argument("--num-experts", type=int, default=None, help="Optional global expert override")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--routing", choices=ROUTING_PRESETS, default="balanced")
    p.add_argument("--volume", choices=("uniform", "ragged"), default="uniform")
    p.add_argument(
        "--expert-placement",
        choices=EXPERT_PLACEMENTS,
        default="default",
        help="Expert-to-rank placement for skewed popularity profiles. balanced uses noisy LPT packing; replicated "
        "also reserves the last slot of --experts-per-rank for a replica that takes load off the busiest ranks",
    )
    p.add_argument(
        "--placement-noise",
        type=float,
        default=0.15,
        help="Log-normal load estimation noise sigma for --expert-placement balanced/replicated (0 = ideal packing)",
    )
    p.add_argument(
        "--replica-fraction",
        type=float,
        default=0.5,
        help="Largest fraction of ranks holding a replica for --expert-placement replicated",
    )
    p.add_argument("--zipf-alpha", type=float, default=1.2)
    p.add_argument("--lognormal-sigma", type=float, default=0.85)
    p.add_argument("--hot-mass", type=float, default=0.8)
    p.add_argument("--local-fraction", type=float, default=0.8)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--comm", choices=("mscclpp-ep", "nccl-ep", "deepep"), default="mscclpp-ep")
    p.add_argument("--comm-mode", choices=("latency", "throughput"), default="latency")
    p.add_argument("--layout", choices=("expert_major", "rank_major", "token_major"), default=None)
    p.add_argument("--combine-mode", choices=("rank_local_reduce", "direct_send"), default="rank_local_reduce")
    p.add_argument("--dispatch-dtype", choices=DISPATCH_DTYPES, default="bf16")
    p.add_argument("--combine-dtype", choices=COMBINE_DTYPES, default="bf16")
    p.add_argument(
        "--combine-inter-domain-dtype",
        choices=COMBINE_INTER_DOMAIN_DTYPES,
        default="fp32",
        help="MSCCL++ hierarchical latency rank_major combine inter-domain partial-sum transfer format",
    )
    p.add_argument("--fp8-scale", type=float, default=1.0)
    p.add_argument("--fp8-input-mode", choices=FP8_INPUT_MODES, default="quantize")
    p.add_argument(
        "--comm-blocks",
        default=None,
        help="Optional EP block/SM budget: 'N' or 'D,C' for mscclpp-ep, scalar 'N' (num_sms) for deepep",
    )
    p.add_argument(
        "--qps-per-peer",
        type=int,
        default=None,
        help="Optional QPs per remote peer (1-4 for mscclpp-ep hierarchical) or QPs per rank (nccl-ep)",
    )
    p.add_argument(
        "--n-tokens-per-chunk",
        type=int,
        default=None,
        help="Optional tokens per RDMA chunk (1-128) for mscclpp-ep hierarchical latency",
    )
    p.add_argument("--compute", choices=("flashinfer", "identity", "none"), default="flashinfer")
    p.add_argument("--activation-dtype", choices=("mxfp8", "fp8_static", "bf16"), default="mxfp8")
    p.add_argument("--weight-dtype", choices=("mxfp4", "mxfp8"), default="mxfp4")
    p.add_argument("--sm-margin", type=int, default=32)
    p.add_argument("--gate-up-clamp", type=float, default=-1.0)
    p.add_argument("--input-mode", choices=("staged", "direct"), default="staged")
    p.add_argument("--combine-route-weights", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--swiglu-bf16-round",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="MegaMoE: round SwiGLU inputs and outputs through BF16, matching the trainer",
    )
    p.add_argument(
        "--mxfp8-quant-fast-math",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="MegaMoE W4A8: use the trainer's fast-math MXFP8 activation scales",
    )
    p.add_argument("--activation-scale", type=float, default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument(
        "--moe-profile",
        "--w4-profile",
        dest="moe_profile",
        nargs="?",
        const="",
        default=None,
        help="Optional MegaMoE W4A8/W8A16 profile JSON path (omit value to use packaged profiles)",
    )
    p.add_argument(
        "--moe-profile-out",
        "--w4-profile-out",
        dest="moe_profile_out",
        default=None,
        help="Optional output path to write/merge the winning MegaMoE W4A8/W8A16 policy in profile JSON format",
    )
    p.add_argument(
        "--trace-out",
        default=None,
        help="Optional Perfetto flame-graph output path (.json or .json.gz) for --backend megamoe "
        "(requires -DMSCCLPP_MEGAMOE_TRACE=1/2 build)",
    )
    p.add_argument("--bootstrap-port", type=int, default=None)
    p.add_argument("--bootstrap-retries", type=int, default=3)
    p.add_argument(
        "--autotune",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable FlashInfer warmup autotuning, or MegaMoE W4A8/W8A16 online policy search",
    )
    p.add_argument("--graph", choices=("none", "mlp", "layer"), default="layer")
    p.add_argument("--graph-batch", type=int, default=10)
    p.add_argument("--graph-timing", choices=("isolated", "steady-state"), default="isolated")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--profile-kernels",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run a separate post-timing Kineto CUDA kernel profiling pass",
    )
    p.add_argument(
        "--flush-l2",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Flush L2 cache before each timed (and profiled) iteration",
    )
    p.add_argument("--check", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--rtol", type=float, default=None)
    p.add_argument("--atol", type=float, default=None)
    p.add_argument("--json-output", default=None)
    return p


def config_from_args(args: argparse.Namespace, *, world_size: int, gpus_per_node: int) -> MoEBenchConfig:
    values = {
        field: getattr(args, field)
        for field in MoEBenchConfig.__dataclass_fields__
        if field not in ("world_size", "gpus_per_node") and hasattr(args, field)
    }
    if "comm_blocks" in values:
        values["comm_blocks"] = parse_comm_blocks(values["comm_blocks"])
    if getattr(args, "num_experts", None) is not None:
        if args.num_experts % world_size:
            raise ValueError(f"--num-experts ({args.num_experts}) must be divisible by world_size ({world_size})")
        values["experts_per_rank"] = args.num_experts // world_size
    cfg = MoEBenchConfig(**{**values, "world_size": world_size, "gpus_per_node": gpus_per_node})
    cfg.validate()
    return cfg
