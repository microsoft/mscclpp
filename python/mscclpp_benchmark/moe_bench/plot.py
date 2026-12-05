# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Optional CLI to plot latency, min-max whiskers, and median/p95 relative delta."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

from .results import (
    between_run_diagnostics,
    route_provenance_key,
    route_provenance_tag,
    series_label,
    workload_signature,
    workload_tag,
)

PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
MARKERS = ("o", "s", "^", "D", "v", "P")
INK = "#253447"
NEUTRAL = "#536174"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.edgecolor": "#a5b2c0",
    "xtick.color": NEUTRAL,
    "ytick.color": NEUTRAL,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "svg.fonttype": "none",
    "svg.hashsalt": "mscclpp-moe-bench-v1",
    "savefig.facecolor": "white",
}


def _series_label(
    summary: dict,
    *,
    workload: str | None = None,
    route_tag: str | None = None,
    include_sm_margin: bool = False,
    include_input_mode: bool = False,
) -> str:
    return series_label(
        summary,
        workload=workload,
        route_tag=route_tag,
        include_sm_margin=include_sm_margin,
        include_input_mode=include_input_mode,
    )


def _token_key(val: Any) -> int | float:
    f = float(val)
    return int(f) if f.is_integer() else f


def load_summaries(paths: list[Path]) -> list[dict]:
    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if any("latency" not in r or "config" not in r for r in records):
        raise ValueError("Input JSON is not a moe_bench summary")
    return records


def _aggregate_records(records: list[dict]) -> dict[str, dict[str, dict[int | float, dict[str, Any]]]]:
    """Group records by ``(routing, series_label[+provenance], tokens)`` without merging mismatched routes."""
    workloads = {workload_signature(rec) for rec in records}
    include_workload = len(workloads) > 1
    megamoe_recs = [r for r in records if r["config"].get("backend") == "megamoe"]
    include_sm_margin = len({r["config"].get("sm_margin") for r in megamoe_recs}) > 1
    include_input_mode = len({r["config"].get("input_mode") for r in megamoe_recs}) > 1

    # Detect (routing, workload, tokens) cells that mix distinct routing provenance digests.
    cell_provs: dict[tuple, set[str]] = defaultdict(set)
    for rec in records:
        cell_key = (rec["config"]["routing"], workload_signature(rec), _token_key(rec["config"]["tokens_per_rank"]))
        cell_provs[cell_key].add(route_provenance_key(rec))

    raw: dict[str, dict[str, dict[int | float, list[tuple[float, float, bool, str]]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for rec in records:
        lat = rec["latency"]["slowest_rank"]
        split_ok = rec.get("stability", {}).get("split_prefix_pass") is True
        wsig = workload_signature(rec)
        tok = _token_key(rec["config"]["tokens_per_rank"])
        rprov = route_provenance_key(rec)
        mixed_prov = len(cell_provs[(rec["config"]["routing"], wsig, tok)]) > 1
        tag = workload_tag(wsig) if include_workload else None
        rtag = route_provenance_tag(rprov) if mixed_prov else None
        lbl = _series_label(
            rec,
            workload=tag,
            route_tag=rtag,
            include_sm_margin=include_sm_margin,
            include_input_mode=include_input_mode,
        )
        raw[rec["config"]["routing"]][lbl][tok].append((float(lat["median_us"]), float(lat["p95_us"]), split_ok, rprov))

    aggregated: dict[str, dict[str, dict[int | float, dict[str, Any]]]] = {}
    for routing, by_lbl in raw.items():
        aggregated[routing] = {}
        for lbl, by_tok in by_lbl.items():
            cells: dict[int | float, dict[str, Any]] = {}
            for tok, vals in sorted(by_tok.items()):
                med_diag = between_run_diagnostics([v[0] for v in vals])
                p95_diag = between_run_diagnostics([v[1] for v in vals])
                stable = (
                    all(v[2] for v in vals)
                    and (med_diag["between_pair_pass"] is not False)
                    and (p95_diag["between_pair_pass"] is not False)
                )
                cells[tok] = {
                    "count": len(vals),
                    "median": med_diag,
                    "p95": p95_diag,
                    "stable": stable,
                    "route_prov": vals[0][3],
                }
            aggregated[routing][lbl] = cells
    return aggregated


def _setup_token_axis(ax, budgets: list[int]) -> None:
    from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

    ax.set_xscale("log", base=2)
    pad = 0.5 if len(budgets) == 1 else 0.37
    ax.set_xlim(budgets[0] * (2**-pad), budgets[-1] * (2**pad))
    ax.xaxis.set_major_locator(FixedLocator(budgets))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", color="#e0e6ed", linewidth=0.65)


def _draw_gap(ax, token: int) -> None:
    ax.plot(token, 0.055, marker="x", color=NEUTRAL, ls="none", ms=5, transform=ax.get_xaxis_transform(), zorder=4)


def _save_figure(fig, out_dir: Path, stem: str, outputs: list[Path]) -> None:
    for ext in ("png", "svg"):
        target = out_dir / f"{stem}.{ext}"
        meta = {"Date": None} if ext == "svg" else {}
        fig.savefig(target, format=ext, dpi=200, metadata=meta)
        outputs.append(target)


def render_plots(records: list[dict], out_dir: Path, *, title: str | None = None) -> list[Path]:
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator, StrMethodFormatter

    out_dir.mkdir(parents=True, exist_ok=True)
    grouped = _aggregate_records(records)
    routings = sorted(grouped)
    labels = sorted({lbl for by_lbl in grouped.values() for lbl in by_lbl})
    budgets = sorted({tok for by_lbl in grouped.values() for cells in by_lbl.values() for tok in cells})
    outputs: list[Path] = []

    with mpl.rc_context(STYLE):
        for metric, ylabel in (("median", "Median latency (us)"), ("p95", "P95 latency (us)")):
            fig, axes = plt.subplots(
                1, len(routings), figsize=(4.6 * len(routings), 4.3), sharey=True, squeeze=False, layout="constrained"
            )
            fig.suptitle(title or f"Unified MoE Benchmark — {metric} latency", fontsize=11)
            legend_entries: dict[str, Any] = {}
            for ax, routing in zip(axes[0], routings):
                _setup_token_axis(ax, budgets)
                ax.set_title(routing, fontweight="semibold", pad=6)
                ax.set_xlabel("Tokens / rank (log2)")
                ax.set_yscale("log", base=2)
                ax.yaxis.set_major_locator(LogLocator(base=2))
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
                ax.yaxis.set_minor_locator(NullLocator())
                for i, lbl in enumerate(labels):
                    cells = grouped[routing].get(lbl, {})
                    if not cells:
                        continue
                    col, mk = PALETTE[i % len(PALETTE)], MARKERS[i % len(MARKERS)]
                    # Use NaN for missing token budgets so lines never bridge across gaps.
                    ys = [cells[t][metric]["median_us"] if t in cells else math.nan for t in budgets]
                    (line,) = ax.plot(budgets, ys, color=col, lw=1.25, alpha=0.85, label=lbl)
                    legend_entries.setdefault(lbl, line)
                    for t in budgets:
                        if t not in cells:
                            _draw_gap(ax, t)
                            continue
                        cell = cells[t]
                        diag = cell[metric]
                        y = diag["median_us"]
                        yerr = [[y - diag["min_us"]], [diag["max_us"] - y]] if cell["count"] >= 2 else None
                        ax.errorbar(
                            t,
                            y,
                            yerr=yerr,
                            marker=mk,
                            ls="none",
                            color=col,
                            markerfacecolor=col if cell["stable"] else "white",
                            markeredgewidth=1.2,
                            ms=5.2,
                            capsize=3.2,
                            elinewidth=1.0,
                            zorder=3,
                        )
            axes[0][0].set_ylabel(ylabel)
            handles = list(legend_entries.values()) + [
                Line2D([], [], label="Stability pass", color=NEUTRAL, marker="o", ls="none", ms=5),
                Line2D([], [], label="Descriptive only", color=NEUTRAL, marker="o", mfc="white", ls="none", ms=5),
                Line2D([], [], label="Missing budget", color=NEUTRAL, marker="x", ls="none", ms=5),
            ]
            fig.legend(
                handles=handles, loc="outside lower center", ncol=min(len(handles), 3), frameon=False, fontsize=8.5
            )
            _save_figure(fig, out_dir, f"latency_{metric}", outputs)
            plt.close(fig)

        if len(labels) == 2:
            b_lbl, c_lbl = labels
            fig, axes = plt.subplots(
                2,
                len(routings),
                figsize=(4.6 * len(routings), 6.6),
                sharex=True,
                sharey="row",
                squeeze=False,
                layout="constrained",
            )
            formula = f"Relative latency delta: ({c_lbl} - {b_lbl}) / {b_lbl} (%)"
            fig.suptitle(f"{title}\n{formula}" if title else formula, fontsize=10.5)
            for row_idx, (metric, ylabel) in enumerate((("median", "Median delta (%)"), ("p95", "P95 delta (%)"))):
                for ax, routing in zip(axes[row_idx], routings):
                    _setup_token_axis(ax, budgets)
                    if row_idx == 0:
                        ax.set_title(routing, fontweight="semibold", pad=6)
                    else:
                        ax.set_xlabel("Tokens / rank (log2)")
                    ax.axhline(0.0, color="#7b8795", lw=0.9)
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                    b_cells = grouped[routing].get(b_lbl, {})
                    c_cells = grouped[routing].get(c_lbl, {})
                    ys = []
                    for t in budgets:
                        if (
                            t not in b_cells
                            or t not in c_cells
                            or b_cells[t].get("route_prov") != c_cells[t].get("route_prov")
                        ):
                            ys.append(math.nan)
                            _draw_gap(ax, t)
                            continue
                        b_d, c_d = b_cells[t][metric], c_cells[t][metric]
                        delta = 100.0 * (c_d["median_us"] - b_d["median_us"]) / b_d["median_us"]
                        ys.append(delta)
                        stable = b_cells[t]["stable"] and c_cells[t]["stable"]
                        yerr = None
                        if b_cells[t]["count"] >= 2 or c_cells[t]["count"] >= 2:
                            lo_d = 100.0 * (c_d["min_us"] - b_d["max_us"]) / b_d["max_us"]
                            hi_d = 100.0 * (c_d["max_us"] - b_d["min_us"]) / b_d["min_us"]
                            yerr = [[max(0.0, delta - lo_d)], [max(0.0, hi_d - delta)]]
                        ax.errorbar(
                            t,
                            delta,
                            yerr=yerr,
                            marker="o",
                            ls="none",
                            color=INK,
                            markerfacecolor=INK if stable else "white",
                            markeredgewidth=1.2,
                            ms=5.0,
                            capsize=3.0,
                            elinewidth=0.95,
                            zorder=3,
                        )
                    ax.plot(budgets, ys, color=INK, lw=1.2, alpha=0.85)
                    ax.margins(y=0.14)
                axes[row_idx][0].set_ylabel(ylabel)
            _save_figure(fig, out_dir, "delta_pct", outputs)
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
