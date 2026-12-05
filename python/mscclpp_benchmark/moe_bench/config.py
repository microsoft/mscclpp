# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Configuration dataclass, validation, and CLI parsing for the unified MoE benchmark."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path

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
    "even",
    "weak_uneven",
    "strong_uneven",
)
ROUTING_ALIASES = {"weak-uneven": "weak_uneven", "strong-uneven": "strong_uneven"}
SUPPORTED_UNFUSED_LAYOUTS = {
    "mscclpp-ep": {"latency": ("expert_major", "rank_major"), "throughput": ("token_major", "rank_major")},
    "nccl-ep": {"latency": ("expert_major", "rank_major"), "throughput": ("token_major", "expert_major")},
}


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
    activation: str = "swiglu"
    routing: str = "balanced"
    route_file: str | None = None
    volume: str = "uniform"
    zipf_alpha: float = 1.2
    lognormal_sigma: float = 0.85
    hot_mass: float = 0.8
    local_fraction: float = 0.8
    frame: int = 0
    comm: str = "mscclpp-ep"
    comm_mode: str = "latency"
    layout: str | None = None
    combine_mode: str = "rank_local_reduce"
    compute: str = "flashinfer"
    activation_dtype: str = "mxfp8"
    weight_dtype: str = "mxfp4"
    sm_margin: int = 32
    gate_up_clamp: float = -1.0
    input_mode: str = "staged"
    combine_route_weights: bool = False
    activation_scale: float | None = None
    cache_dir: str | None = None
    w4_profile: str | None = None
    bootstrap_port: int | None = None
    bootstrap_retries: int = 3
    graph: str = "layer"
    graph_batch: int = 10
    graph_timing: str = "isolated"
    warmup: int = 10
    iterations: int = 50
    seed: int = 42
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
        return self.layout or ("expert_major" if self.comm_mode == "latency" else "token_major")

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
        pos_ints = ("world_size", "gpus_per_node", "tokens_per_rank", "hidden", "intermediate", "experts_per_rank")
        for name in pos_ints:
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be a positive integer; got {val!r}")
        if self.world_size % self.gpus_per_node:
            raise ValueError(f"gpus_per_node ({self.gpus_per_node}) must divide world_size ({self.world_size})")
        if type(self.top_k) is not int or not 1 <= self.top_k <= self.num_experts:
            raise ValueError(f"top_k ({self.top_k}) must be in [1, {self.num_experts}]")
        if (
            self.activation != "swiglu"
            or self.routing not in ROUTING_PRESETS
            or self.volume not in ("uniform", "ragged")
        ):
            raise ValueError("Invalid activation, routing preset, or volume mode")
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
        if self.warmup < 0 or self.iterations < 1 or self.frame < 0 or not 0 <= self.seed < 2**63:
            raise ValueError("Invalid warmup, iterations, frame, or seed")
        if type(self.bootstrap_retries) is not int or self.bootstrap_retries < 1:
            raise ValueError(f"bootstrap_retries must be a positive integer; got {self.bootstrap_retries!r}")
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

        if self.backend == "unfused":
            if self.comm not in SUPPORTED_UNFUSED_LAYOUTS or self.comm_mode not in ("latency", "throughput"):
                raise ValueError(f"Unsupported unfused comm={self.comm!r} or comm_mode={self.comm_mode!r}")
            layout = self.effective_layout
            if layout not in SUPPORTED_UNFUSED_LAYOUTS[self.comm][self.comm_mode]:
                raise ValueError(f"{self.comm} mode={self.comm_mode} does not support layout={layout!r}")
            if self.combine_mode not in ("rank_local_reduce", "direct_send"):
                raise ValueError(f"Unsupported combine_mode={self.combine_mode!r}")
            if self.combine_mode == "direct_send" and (
                self.comm != "mscclpp-ep" or self.comm_mode != "latency" or layout != "expert_major"
            ):
                raise ValueError("combine_mode='direct_send' is supported only for mscclpp-ep latency + expert_major")
            if self.comm == "nccl-ep" and self.comm_mode == "throughput":
                if self.graph == "layer":
                    raise ValueError("nccl-ep throughput does not support --graph layer; use mlp or none")
                if self.capacity_tokens % 2:
                    raise ValueError(
                        f"nccl-ep throughput requires even capacity_tokens "
                        f"(got {self.capacity_tokens} for tokens_per_rank={self.tokens_per_rank}, volume={self.volume!r})"
                    )
            if self.compute not in ("flashinfer", "identity"):
                raise ValueError(f"Unsupported compute={self.compute!r}")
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
        description="Unified MoE benchmark for unfused EP + grouped-GEMM and fused kernels.",
        argument_default=argparse.SUPPRESS,
    )
    p.add_argument("--config", type=Path, help="Optional YAML defaults file")
    p.add_argument("--backend", help="Registered MoELayerBackend name (default: unfused)")
    p.add_argument(
        "--tokens", "--tokens-per-rank", dest="tokens_per_rank", type=int, help="Tokens per rank (default: 128)"
    )
    p.add_argument("--hidden", type=int, help="Hidden dimension (default: 4096)")
    p.add_argument("--intermediate", type=int, help="Intermediate dimension (default: 4608)")
    p.add_argument("--experts-per-rank", type=int, help="Local experts per rank (default: 16)")
    p.add_argument("--num-experts", type=int, help="Optional global expert override")
    p.add_argument("--top-k", type=int, help="Top-k experts per token (default: 8)")
    p.add_argument(
        "--routing",
        type=lambda s: ROUTING_ALIASES.get(s, s),
        choices=ROUTING_PRESETS,
        help="Routing preset (default: balanced)",
    )
    p.add_argument(
        "--route-file",
        help="Optional pre-generated .npz route frame (counts, ids, weights) for deterministic replay",
    )
    p.add_argument("--volume", choices=("uniform", "ragged"), help="Per-rank token volume (default: uniform)")
    p.add_argument("--zipf-alpha", type=float, help="Zipf exponent (default: 1.2)")
    p.add_argument("--lognormal-sigma", type=float, help="LogNormal sigma (default: 0.85)")
    p.add_argument("--hot-mass", type=float, help="Probability mass for hot_last_rank (default: 0.8)")
    p.add_argument("--local-fraction", type=float, help="Local routing fraction (default: 0.8)")
    p.add_argument("--frame", type=int, help="Synthetic routing frame index (default: 0)")
    p.add_argument("--comm", choices=("mscclpp-ep", "nccl-ep"), help="Unfused comm backend (default: mscclpp-ep)")
    p.add_argument("--comm-mode", choices=("latency", "throughput"), help="EP comm mode (default: latency)")
    p.add_argument(
        "--layout", choices=("expert_major", "rank_major", "token_major"), help="Dispatch layout (default: auto)"
    )
    p.add_argument(
        "--combine-mode", choices=("rank_local_reduce", "direct_send"), help="Combine mode (default: rank_local_reduce)"
    )
    p.add_argument(
        "--compute", choices=("flashinfer", "identity"), help="Unfused compute backend (default: flashinfer)"
    )
    p.add_argument(
        "--activation-dtype", choices=("mxfp8", "fp8_static", "bf16"), help="Activation dtype (default: mxfp8)"
    )
    p.add_argument("--weight-dtype", choices=("mxfp4", "mxfp8"), help="Weight dtype (default: mxfp4)")
    p.add_argument("--sm-margin", type=int, help="MegaMoE SM margin (default: 32)")
    p.add_argument("--gate-up-clamp", type=float, help="MegaMoE gate/up clamp (default: -1.0)")
    p.add_argument("--input-mode", choices=("staged", "direct"), help="MegaMoE input staging mode (default: staged)")
    p.add_argument(
        "--combine-route-weights",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="Apply route weights in combine (default: false)",
    )
    p.add_argument("--activation-scale", type=float, help="Static FP8 activation scale")
    p.add_argument("--cache-dir", help="MegaMoE kernel JIT cache directory")
    p.add_argument("--w4-profile", nargs="?", const="", help="MegaMoE W4A8 kernel profile JSON")
    p.add_argument("--bootstrap-port", type=int, help="MSCCL++ TcpBootstrap port")
    p.add_argument("--bootstrap-retries", type=int, help="Bounded TcpBootstrap initialization attempts (default: 3)")
    p.add_argument("--graph", choices=("none", "mlp", "layer"), help="CUDA graph mode (default: layer)")
    p.add_argument("--graph-batch", type=int, help="Calls captured per layer graph replay (default: 10)")
    p.add_argument(
        "--graph-timing", choices=("isolated", "steady-state"), help="Graph replay timing mode (default: isolated)"
    )
    p.add_argument("--warmup", type=int, help="Warmup iterations (default: 10)")
    p.add_argument("--iterations", type=int, help="Timed iterations (default: 50)")
    p.add_argument("--seed", type=int, help="RNG seed (default: 42)")
    p.add_argument(
        "--check",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help="Run reference correctness checks (default: false)",
    )
    p.add_argument("--rtol", type=float, help="Correctness relative tolerance")
    p.add_argument("--atol", type=float, help="Correctness absolute tolerance")
    p.add_argument("--json-output", help="Path to write structured JSON summary")
    return p


def config_from_args(args: argparse.Namespace, *, world_size: int, gpus_per_node: int) -> MoEBenchConfig:
    values: dict = {}
    if getattr(args, "config", None) is not None:
        import yaml

        loaded = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError("--config YAML must contain a mapping")
        allowed_keys = (set(MoEBenchConfig.__dataclass_fields__) - {"world_size", "gpus_per_node"}) | {"num_experts"}
        unknown = set(loaded) - allowed_keys
        if unknown:
            raise ValueError(f"Unknown --config YAML keys: {', '.join(sorted(unknown))}")
        if isinstance(loaded.get("routing"), str):
            loaded["routing"] = ROUTING_ALIASES.get(loaded["routing"], loaded["routing"])
        values.update(loaded)
    # Only explicitly provided CLI flags override YAML defaults; unset fields fall back to MoEBenchConfig defaults.
    yaml_num_experts = values.pop("num_experts", None)
    for field in MoEBenchConfig.__dataclass_fields__:
        if field not in ("world_size", "gpus_per_node") and hasattr(args, field):
            values[field] = getattr(args, field)
    if hasattr(args, "num_experts"):
        num_experts = args.num_experts
    elif hasattr(args, "experts_per_rank"):
        num_experts = None
    else:
        num_experts = yaml_num_experts
    if num_experts is not None:
        if num_experts % world_size:
            raise ValueError(f"--num-experts ({num_experts}) must be divisible by world_size ({world_size})")
        values["experts_per_rank"] = num_experts // world_size
    cfg = MoEBenchConfig(**{**values, "world_size": world_size, "gpus_per_node": gpus_per_node})
    cfg.validate()
    return cfg
