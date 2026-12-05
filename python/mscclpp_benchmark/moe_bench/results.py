# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Latency aggregation, split/prefix stability diagnostics, and strict JSON reporting."""

from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
import math
from pathlib import Path
import statistics

import numpy as np

from .routing import format_traffic_table

SCHEMA_VERSION = 1
PHASES = ("dispatch", "compute", "combine", "total")

_OPTIONAL_PACKAGES = (
    ("torch", "torch"),
    ("mscclpp", "mscclpp"),
    ("flashinfer_python", "flashinfer-python"),
    ("nvidia_cutlass_dsl", "nvidia-cutlass-dsl"),
    ("nccl_extensions", "nccl-extensions"),
    ("nccl4py", "nccl4py"),
    ("nvidia_nccl_cu13", "nvidia-nccl-cu13"),
    ("deep_ep", "deep_ep"),
)


def collect_installed_versions() -> dict[str, str]:
    """Collect installed versions of benchmark and backend packages without failing on missing extras."""
    versions: dict[str, str] = {}
    for key, dist_name in _OPTIONAL_PACKAGES:
        try:
            versions[key] = pkg_version(dist_name)
        except PackageNotFoundError:
            continue
    try:
        import torch

        if getattr(torch, "version", None) is not None and getattr(torch.version, "cuda", None) is not None:
            versions["torch_cuda"] = str(torch.version.cuda)
        if "torch" not in versions and getattr(torch, "__version__", None):
            versions["torch"] = str(torch.__version__)
    except ImportError:
        pass
    return versions


def digest_arrays(*arrays) -> str:
    """Deterministic SHA-256 over array/tensor dtype, shape, and raw contiguous bytes."""
    h = hashlib.sha256()
    for item in arrays:
        if hasattr(item, "detach"):
            import torch

            t = item.detach().contiguous()
            dtype_str = str(t.dtype)
            shape = list(t.shape)
            raw = t.view(torch.uint8).cpu().numpy()
        else:
            a = np.ascontiguousarray(item)
            dtype_str = a.dtype.str
            shape = list(a.shape)
            raw = a
        h.update(json.dumps([dtype_str, shape], separators=(",", ":")).encode())
        h.update(memoryview(raw).cast("B"))
    return h.hexdigest()


def digest_strings(values: list[str]) -> str:
    """Deterministic SHA-256 over an ordered list of strings (e.g., per-rank digests)."""
    h = hashlib.sha256()
    h.update(json.dumps(values, separators=(",", ":")).encode())
    return h.hexdigest()


def percentile(ordered: list[float], fraction: float) -> float:
    idx = (len(ordered) - 1) * fraction
    lo = int(idx)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (idx - lo)


def latency_stats(values: list[float], *, allow_zero: bool = False) -> dict[str, float]:
    if not values or any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero) for v in values
    ):
        raise ValueError("Latency samples must be nonempty, finite, and positive (or nonnegative for phases)")
    ordered = sorted(float(v) for v in values)
    return {
        "median_us": percentile(ordered, 0.50),
        "p95_us": percentile(ordered, 0.95),
        "mean_us": statistics.mean(ordered),
        "min_us": ordered[0],
        "max_us": ordered[-1],
    }


def stability_diagnostics(samples: list[float], *, max_drift_pct: float = 5.0) -> dict:
    """Split-half and 75%-prefix stability checks on slowest-rank latency series."""
    n = len(samples)
    if n < 4:
        return {"sample_count": n, "max_drift_pct_threshold": max_drift_pct, "split_prefix_pass": None}
    first, second = sorted(samples[: n // 2]), sorted(samples[n // 2 :])
    prefix, full = sorted(samples[: max(2, int(math.ceil(0.75 * n)))]), sorted(samples)
    med, p95 = max(percentile(full, 0.50), 1e-9), max(percentile(full, 0.95), 1e-9)
    split_med = abs(percentile(second, 0.50) - percentile(first, 0.50)) / med * 100.0
    split_p95 = abs(percentile(second, 0.95) - percentile(first, 0.95)) / p95 * 100.0
    pref_med = abs(percentile(prefix, 0.50) - percentile(full, 0.50)) / med * 100.0
    return {
        "sample_count": n,
        "max_drift_pct_threshold": max_drift_pct,
        "first_half_median_us": percentile(first, 0.50),
        "second_half_median_us": percentile(second, 0.50),
        "split_median_drift_pct": split_med,
        "split_p95_drift_pct": split_p95,
        "prefix_75_median_drift_pct": pref_med,
        "split_prefix_pass": split_med <= max_drift_pct
        and split_p95 <= max_drift_pct * 2.0
        and pref_med <= max_drift_pct,
    }


def between_run_diagnostics(run_values: list[float], *, max_spread_pct: float = 5.0) -> dict:
    """Check min-max spread across repeated or paired AB/BA runs for the same cell."""
    n = len(run_values)
    if n < 2:
        val = float(run_values[0]) if n == 1 else None
        return {
            "run_count": n,
            "max_spread_pct_threshold": max_spread_pct,
            "min_us": val,
            "max_us": val,
            "median_us": val,
            "spread_pct": None,
            "between_pair_pass": None,
        }
    vals = [float(v) for v in run_values]
    if any(not math.isfinite(v) or v <= 0 for v in vals):
        raise ValueError("Between-run latency values must be finite and positive")
    lo, hi, med = min(vals), max(vals), statistics.median(vals)
    spread_pct = (hi - lo) / max(med, 1e-9) * 100.0
    return {
        "run_count": n,
        "max_spread_pct_threshold": max_spread_pct,
        "min_us": lo,
        "max_us": hi,
        "median_us": med,
        "spread_pct": spread_pct,
        "between_pair_pass": spread_pct <= max_spread_pct,
    }


def summarize_run(
    *,
    config_dict: dict,
    per_rank_totals_us: list[list[float]],
    per_rank_phases_us: list[list[dict[str, float]] | None],
    active_tokens_per_rank: list[int],
    traffic: dict,
    expert_load: dict,
    metadata: dict,
    correctness: dict | None = None,
) -> dict:
    if (
        not per_rank_totals_us
        or not per_rank_totals_us[0]
        or any(len(r) != len(per_rank_totals_us[0]) for r in per_rank_totals_us)
    ):
        raise ValueError("Every rank must report the same nonzero number of latency samples")
    slowest_us = [max(s[i] for s in per_rank_totals_us) for i in range(len(per_rank_totals_us[0]))]
    global_stats = latency_stats(slowest_us)
    per_rank = []
    for r, totals in enumerate(per_rank_totals_us):
        entry: dict = {"rank": r, "active_tokens": active_tokens_per_rank[r], "total": latency_stats(totals)}
        if per_rank_phases_us[r]:
            entry["phases"] = {
                p: latency_stats([s[f"{p}_us"] for s in per_rank_phases_us[r]], allow_zero=p != "total")
                for p in PHASES
                if f"{p}_us" in per_rank_phases_us[r][0]
            }
        per_rank.append(entry)

    phase_summary = None
    if all(per_rank_phases_us):
        phase_summary = {}
        for p in ("dispatch", "compute", "combine"):
            k = f"{p}_us"
            if k in per_rank_phases_us[0][0]:
                meds = [latency_stats([s[k] for s in rp], allow_zero=True)["median_us"] for rp in per_rank_phases_us]
                phase_summary[p] = {
                    "mean_of_rank_medians_us": statistics.mean(meds),
                    "max_rank_median_us": max(meds),
                    "min_rank_median_us": min(meds),
                }

    return {
        "schema_version": SCHEMA_VERSION,
        "config": config_dict,
        "metadata": metadata,
        "latency": {
            "slowest_rank": global_stats,
            "throughput_tokens_per_s": sum(active_tokens_per_rank) * 1e6 / global_stats["median_us"],
            "slowest_rank_samples_us": slowest_us,
            "phases": phase_summary,
        },
        "stability": stability_diagnostics(slowest_us),
        "traffic": traffic,
        "expert_load": expert_load,
        "correctness": correctness,
        "ranks": per_rank,
    }


def workload_signature(summary: dict) -> tuple[int, int, int, int, int]:
    """Return ``(world_size, hidden, intermediate, num_experts, top_k)`` for a summary record."""
    cfg = summary["config"]
    world = int(
        cfg.get("world_size")
        or len(summary.get("ranks", []))
        or len(summary.get("traffic", {}).get("per_rank", []))
        or 1
    )
    hidden = int(cfg["hidden"])
    inter = int(cfg["intermediate"])
    experts = int(cfg.get("num_experts") or (int(cfg["experts_per_rank"]) * world))
    topk = int(cfg["top_k"])
    return (world, hidden, inter, experts, topk)


def workload_tag(sig: tuple[int, int, int, int, int]) -> str:
    w, h, i, e, k = sig
    return f"EP{w} H{h} I{i} E{e} K{k}"


def route_provenance_key(summary: dict) -> str:
    """Return normalized routing SHA-256 provenance digest or ``'unverified'`` when absent."""
    sha = ((summary.get("metadata") or {}).get("provenance") or {}).get("route_sha256")
    return str(sha) if sha else "unverified"


def route_provenance_tag(key: str) -> str:
    return "route=unverified" if key == "unverified" else f"route={key[:8]}"


def series_label(
    summary: dict,
    *,
    workload: str | None = None,
    route_tag: str | None = None,
    include_sm_margin: bool = False,
    include_input_mode: bool = False,
) -> str:
    """Build a concise, distinguishing series label for a benchmark summary record."""
    cfg = summary["config"]
    graph = cfg.get("graph", "none")
    batch = cfg.get("effective_graph_batch", 1)
    graph_tag = f"graph={graph}x{batch}" if graph == "layer" and batch > 1 else f"graph={graph}"
    if cfg["backend"] == "unfused":
        details = [cfg["compute"]]
        if cfg.get("comm") == "mscclpp-ep" and cfg.get("combine_mode"):
            details.append(cfg["combine_mode"])
        details.append(graph_tag)
        if cfg.get("volume") == "ragged":
            details.append("ragged")
        label = f"{cfg['comm']}/{cfg['comm_mode']}/{cfg['effective_layout']} ({', '.join(details)})"
    else:
        details = [f"{cfg['weight_dtype']}/{cfg['activation_dtype']}", graph_tag]
        if cfg.get("volume") == "ragged":
            details.append("ragged")
        if include_input_mode and cfg.get("input_mode"):
            details.append(cfg["input_mode"])
        elif cfg.get("input_mode") == "direct":
            details.append("direct")
        if include_sm_margin and cfg.get("sm_margin") is not None:
            details.append(f"sm={cfg['sm_margin']}")
        if cfg.get("combine_route_weights") is True:
            details.append("combine_rw")
        clamp = cfg.get("gate_up_clamp")
        if clamp is not None and clamp >= 0:
            details.append(f"clamp={clamp:g}")
        scale = cfg.get("activation_scale")
        if scale is not None:
            details.append(f"scale={scale:g}")
        if cfg.get("w4_profile") is not None:
            prof = Path(cfg["w4_profile"]).name if cfg["w4_profile"] else "packaged"
            details.append(f"profile={prof}")
        label = f"{cfg['backend']} ({', '.join(details)})"
    suffixes = [s for s in (workload, route_tag) if s]
    return f"{label} [{' | '.join(suffixes)}]" if suffixes else label


def write_json(path: str | Path, data: dict) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
    tmp.replace(dest)
    return dest


def format_stability(split_prefix_pass: bool | None, between_pair_pass: bool | None = None) -> str:
    """Format split-prefix and optional between-pair stability flags consistently."""
    if split_prefix_pass is None and between_pair_pass is None:
        return "-"
    parts = []
    if split_prefix_pass is not None:
        parts.append("PASS" if split_prefix_pass else "WARN")
    if between_pair_pass is not None:
        parts.append("pair:PASS" if between_pair_pass else "pair:WARN")
    return " / ".join(parts)


def format_summary(summary: dict) -> str:
    cfg, lat, stab = summary["config"], summary["latency"]["slowest_rank"], summary["stability"]
    lines = [
        f"\n=== Unified MoE Benchmark [{cfg['backend']}] ===",
        f"World: {cfg['world_size']} ({cfg['gpus_per_node']}/node) | Tokens/rank: {cfg['tokens_per_rank']} ({cfg['volume']}) | "
        f"H={cfg['hidden']} I={cfg['intermediate']} | Experts: {cfg['num_experts']} ({cfg['experts_per_rank']}/rank), top_k={cfg['top_k']}",
        f"Routing: {cfg['routing']} | Graph: {cfg['graph']} (batch={cfg['effective_graph_batch']}) | Warmup: {cfg['warmup']}, Iters: {cfg['iterations']}",
        f"Slowest-rank latency: median={lat['median_us']:.2f} us | p95={lat['p95_us']:.2f} us | mean={lat['mean_us']:.2f} us | min={lat['min_us']:.2f} us | max={lat['max_us']:.2f} us",
        f"Global throughput (@median): {summary['latency']['throughput_tokens_per_s']:,.1f} tokens/s",
    ]
    if summary["latency"].get("phases"):
        lines.append(
            "Phase medians (max rank): "
            + " | ".join(f"{k}={v['max_rank_median_us']:.2f} us" for k, v in summary["latency"]["phases"].items())
        )
    if stab.get("split_prefix_pass") is not None:
        tag = format_stability(stab["split_prefix_pass"])
        lines.append(
            f"Stability [{tag}]: split median={stab['split_median_drift_pct']:.2f}%, p95={stab['split_p95_drift_pct']:.2f}%, prefix-75={stab['prefix_75_median_drift_pct']:.2f}%"
        )
    if summary.get("correctness") is not None:
        c = summary["correctness"]
        lines.append(
            f"Correctness [{c['status']}]: max_abs_error={c['max_abs_error']:.4g}, max_tol_frac={c['max_tolerance_fraction']}"
        )
    lines.extend(["", format_traffic_table(summary["traffic"])])
    return "\n".join(lines)
