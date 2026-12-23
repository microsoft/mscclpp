# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Latency aggregation, split/prefix stability diagnostics, and strict JSON reporting."""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics

from .routing import format_traffic_table

SCHEMA_VERSION = 1
PHASES = ("dispatch", "compute", "combine", "total")
DISPATCH_KERNEL_SUBSTRS = (
    "dispatch",
    "synchronizethroughputpeers",
    "sparse_to_dense_prob",
    "dense_to_sparse_prob",
    "local_permute_dup",
)
COMBINE_KERNEL_SUBSTRS = ("combine", "local_permute_reduce")


def _device_time_us(event) -> float:
    val = getattr(event, "self_device_time_total", None)
    if val is None:
        val = getattr(event, "self_cuda_time_total", 0.0)
    return float(val)


def extract_kernel_profile(key_averages) -> dict:
    """Extract per-kernel CUDA averages and dispatch/combine aggregates from Kineto key_averages()."""
    kernels: dict[str, dict[str, float | int]] = {}
    dispatch_us = 0.0
    combine_us = 0.0
    for ev in key_averages:
        count = int(getattr(ev, "count", 0))
        dev_us = _device_time_us(ev)
        if count <= 0 or dev_us <= 0.0 or not math.isfinite(dev_us):
            continue
        key = str(getattr(ev, "key", ""))
        avg_us = dev_us / count
        if key in kernels:
            prev = kernels[key]
            total_c = int(prev["count"]) + count
            total_t = float(prev["total_us"]) + dev_us
            kernels[key] = {"avg_us": total_t / total_c, "total_us": total_t, "count": total_c}
        else:
            kernels[key] = {"avg_us": avg_us, "total_us": dev_us, "count": count}
        base_name = key.split("<", 1)[0].lower()
        if any(s in base_name for s in DISPATCH_KERNEL_SUBSTRS):
            dispatch_us += avg_us
        if any(s in base_name for s in COMBINE_KERNEL_SUBSTRS):
            combine_us += avg_us
    return {"kernels": kernels, "dispatch_us": dispatch_us, "combine_us": combine_us}


def summarize_kernel_profile(per_rank_profiles: list[dict], *, profile_iterations: int, flush_l2: bool) -> dict:
    """Aggregate per-rank Kineto kernel profiles into avg/min/max across ranks."""
    names = sorted({name for p in per_rank_profiles for name in p.get("kernels", {})})
    rows = []
    for name in names:
        avgs = [float(p["kernels"][name]["avg_us"]) for p in per_rank_profiles if name in p.get("kernels", {})]
        counts = [int(p["kernels"][name]["count"]) for p in per_rank_profiles if name in p.get("kernels", {})]
        rows.append(
            {
                "name": name,
                "avg_us": statistics.mean(avgs),
                "min_us": min(avgs),
                "max_us": max(avgs),
                "count": int(round(statistics.mean(counts))),
            }
        )
    rows.sort(key=lambda r: r["avg_us"], reverse=True)

    def _agg(field: str) -> dict[str, float] | None:
        vals = [float(p.get(field, 0.0)) for p in per_rank_profiles]
        if not vals or any(v <= 0.0 for v in vals):
            return None
        return {"avg_us": statistics.mean(vals), "min_us": min(vals), "max_us": max(vals)}

    return {
        "profile_iterations": profile_iterations,
        "flush_l2": flush_l2,
        "dispatch": _agg("dispatch_us"),
        "combine": _agg("combine_us"),
        "kernels": rows,
    }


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
    kernel_profile: dict | None = None,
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
        "kernel_profile": kernel_profile,
        "ranks": per_rank,
    }


def write_json(path: str | Path, data: dict) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
    tmp.replace(dest)
    return dest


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
        tag = "PASS" if stab["split_prefix_pass"] else "WARN"
        lines.append(
            f"Stability [{tag}]: split median={stab['split_median_drift_pct']:.2f}%, p95={stab['split_p95_drift_pct']:.2f}%, prefix-75={stab['prefix_75_median_drift_pct']:.2f}%"
        )
    if summary.get("correctness") is not None:
        c = summary["correctness"]
        lines.append(
            f"Correctness [{c['status']}]: max_abs_error={c['max_abs_error']:.4g}, max_tol_frac={c['max_tolerance_fraction']}"
        )
    meta = summary.get("metadata") or {}
    if meta.get("autotune_results"):
        results = meta["autotune_results"]
        ok = [r for r in results if r.get("status") == "ok"]
        lines.append(
            f"MegaMoE autotune ({len(results)} candidates, {len(ok)} ok, selection={meta.get('kernel_selection')}):"
        )
        for rank_idx, rec in enumerate(ok[:5], 1):
            lines.append(f"  #{rank_idx}  {rec['median_us']:7.2f} us  [stage {rec['stage']}]  {rec['label']}")
        if meta.get("moe_profile_out"):
            lines.append(f"  Saved MegaMoE profile: {meta['moe_profile_out']}")
    if meta.get("trace_out"):
        lines.append(f"Perfetto trace: {meta['trace_out']}")
    if summary.get("kernel_profile") is not None:
        kp = summary["kernel_profile"]
        lines.append(f"Kernel profile (Kineto, {kp['profile_iterations']} iters, flush_l2={kp['flush_l2']}):")
        if kp.get("dispatch") is not None:
            d = kp["dispatch"]
            lines.append(
                f"  Dispatch kernels: avg={d['avg_us']:.2f} us | min={d['min_us']:.2f} us | max={d['max_us']:.2f} us"
            )
        if kp.get("combine") is not None:
            cb = kp["combine"]
            lines.append(
                f"  Combine kernels:  avg={cb['avg_us']:.2f} us | min={cb['min_us']:.2f} us | max={cb['max_us']:.2f} us"
            )
        for k in kp.get("kernels", [])[:10]:
            lines.append(
                f"  {k['name']}: avg={k['avg_us']:.2f} us | min={k['min_us']:.2f} us | max={k['max_us']:.2f} us (count={k['count']})"
            )
    lines.extend(["", format_traffic_table(summary["traffic"])])
    return "\n".join(lines)
