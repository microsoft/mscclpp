# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Optional CLI to plot latency and relative delta across moe_bench JSON summaries."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
MARKERS = ("o", "s", "^", "D", "v", "P")


def _workload_signature(summary: dict) -> tuple[int, int, int, int, int]:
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


def _workload_tag(sig: tuple[int, int, int, int, int]) -> str:
    w, h, i, e, k = sig
    return f"EP{w} H{h} I{i} E{e} K{k}"


def _series_label(summary: dict, *, workload_tag: str | None = None) -> str:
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
        if cfg.get("input_mode") == "direct":
            details.append("direct")
        if cfg.get("w4_profile") is not None:
            prof = Path(cfg["w4_profile"]).name if cfg["w4_profile"] else "packaged"
            details.append(f"profile={prof}")
        label = f"{cfg['backend']} ({', '.join(details)})"
    return f"{label} [{workload_tag}]" if workload_tag else label


def load_summaries(paths: list[Path]) -> list[dict]:
    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if any("latency" not in r or "config" not in r for r in records):
        raise ValueError("Input JSON is not a moe_bench summary")
    return records


def _aggregate_records(records: list[dict]) -> dict[str, dict[str, list[tuple[int, float, float, bool]]]]:
    """Group records by (routing, series_label[+workload], tokens), taking medians over repeated runs."""
    workloads = {_workload_signature(rec) for rec in records}
    include_workload = len(workloads) > 1
    raw: dict[str, dict[str, dict[int, list[tuple[float, float, bool]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for rec in records:
        lat = rec["latency"]["slowest_rank"]
        stable = rec.get("stability", {}).get("split_prefix_pass") is not False
        tag = _workload_tag(_workload_signature(rec)) if include_workload else None
        raw[rec["config"]["routing"]][_series_label(rec, workload_tag=tag)][
            int(rec["config"]["tokens_per_rank"])
        ].append((float(lat["median_us"]), float(lat["p95_us"]), stable))
    aggregated: dict[str, dict[str, list[tuple[int, float, float, bool]]]] = {}
    for routing, by_lbl in raw.items():
        aggregated[routing] = {}
        for lbl, by_tok in by_lbl.items():
            aggregated[routing][lbl] = [
                (
                    tok,
                    statistics.median(v[0] for v in vals),
                    statistics.median(v[1] for v in vals),
                    all(v[2] for v in vals),
                )
                for tok, vals in sorted(by_tok.items())
            ]
    return aggregated


def render_plots(records: list[dict], out_dir: Path, *, title: str | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    grouped = _aggregate_records(records)
    routings = sorted(grouped)
    labels = sorted({lbl for by_lbl in grouped.values() for lbl in by_lbl})
    outputs: list[Path] = []

    for idx_m, (metric, ylabel) in enumerate((("median", "Median latency (us)"), ("p95", "P95 latency (us)"))):
        fig, axes = plt.subplots(1, len(routings), figsize=(4.5 * len(routings), 4.0), sharey=True, squeeze=False)
        fig.suptitle(title or f"Unified MoE Benchmark — {metric} latency", fontsize=11)
        legend_entries: dict[str, object] = {}
        for ax, routing in zip(axes[0], routings):
            ax.set(title=routing, xlabel="Tokens / rank")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.grid(True, axis="y", alpha=0.35)
            for i, lbl in enumerate(labels):
                pts = grouped[routing].get(lbl, [])
                if not pts:
                    continue
                xs, ys = [p[0] for p in pts], [p[1 + idx_m] for p in pts]
                col, mk = PALETTE[i % len(PALETTE)], MARKERS[i % len(MARKERS)]
                (line,) = ax.plot(xs, ys, color=col, lw=1.3, alpha=0.85, label=lbl)
                legend_entries.setdefault(lbl, line)
                for x, y, (_, _, _, st) in zip(xs, ys, pts):
                    ax.plot(x, y, color=col, marker=mk, ms=5.5, mfc=col if st else "white", mew=1.2)
        axes[0][0].set_ylabel(ylabel)
        if legend_entries:
            fig.legend(
                list(legend_entries.values()),
                list(legend_entries.keys()),
                loc="lower center",
                ncol=min(len(legend_entries), 3),
                frameon=False,
                fontsize=8.5,
            )
        fig.tight_layout(rect=(0, 0.08, 1, 0.93))
        for ext in ("png", "svg"):
            p = out_dir / f"latency_{metric}.{ext}"
            fig.savefig(p, dpi=180)
            outputs.append(p)
        plt.close(fig)

    if len(labels) == 2:
        b_lbl, c_lbl = labels
        fig, axes = plt.subplots(1, len(routings), figsize=(4.5 * len(routings), 3.6), sharey=True, squeeze=False)
        fig.suptitle(title or f"Relative median delta: ({c_lbl} - {b_lbl}) / {b_lbl} (%)", fontsize=10)
        for ax, routing in zip(axes[0], routings):
            ax.set(title=routing, xlabel="Tokens / rank")
            ax.set_xscale("log", base=2)
            ax.axhline(0.0, color="#666666", lw=0.9)
            ax.grid(True, axis="y", alpha=0.35)
            bm = {t: m for t, m, _, _ in grouped[routing].get(b_lbl, [])}
            cm = {t: m for t, m, _, _ in grouped[routing].get(c_lbl, [])}
            xs = sorted(set(bm) & set(cm))
            if xs:
                ax.plot(xs, [100.0 * (cm[t] - bm[t]) / bm[t] for t in xs], color="#253447", marker="o", lw=1.3)
        axes[0][0].set_ylabel("Median delta (%)")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        for ext in ("png", "svg"):
            p = out_dir / f"delta_median.{ext}"
            fig.savefig(p, dpi=180)
            outputs.append(p)
        plt.close(fig)
    return outputs


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--title", default=None)
    args = p.parse_args(argv)
    for out in render_plots(load_summaries(args.inputs), args.out_dir, title=args.title):
        print(out)


if __name__ == "__main__":
    main()
