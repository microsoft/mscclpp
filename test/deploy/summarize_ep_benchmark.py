#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Summarize unified MoE/EP benchmark results written by run-ep-benchmark.sh.

Reads cases.tsv (case table), ep-<case>.json (moe_bench --json-output) and ep-<case>.status
(exit code or "skipped") from a results directory and writes there:
  results.json  every parsed metric, plus versions and workload
  results.csv   one row per case
  summary.md    comparison tables for the Azure Pipelines run summary page
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
from pathlib import Path

COMM_NAMES = {"mscclpp-ep": "MSCCL++ EP", "nccl-ep": "NCCL-EP", "deepep": "DeepEP"}
REFERENCE_COMM = "mscclpp-ep"
GROUP_TITLES = {
    "comm-latency": "EP dispatch + combine, latency mode (`--compute none`)",
    "comm-throughput": "EP dispatch + combine, throughput mode (`--compute none`)",
    "layer": "MoE layer: unfused EP + FlashInfer MXFP8/MXFP4 grouped GEMM vs fused MSCCL++ MegaMoE (W4A8)",
}


def read_cases(results_dir: Path) -> list[dict]:
    with open(results_dir / "cases.tsv", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _get(data: dict | None, *keys):
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def parse_result(data: dict) -> dict:
    """Flatten the moe_bench JSON summary into the metrics shown in the comparison tables."""
    cfg = data.get("config", {})
    meta = data.get("metadata", {})
    latency = data.get("latency", {})
    correctness = data.get("correctness")
    return {
        "ranks": cfg.get("world_size"),
        "layer_backend": meta.get("layer_backend", cfg.get("backend")),
        "layout": cfg.get("effective_layout") if cfg.get("backend") == "unfused" else None,
        "combine_mode": cfg.get("combine_mode") if cfg.get("backend") == "unfused" else None,
        "graph": cfg.get("graph"),
        "median_us": _get(latency, "slowest_rank", "median_us"),
        "p95_us": _get(latency, "slowest_rank", "p95_us"),
        "mean_us": _get(latency, "slowest_rank", "mean_us"),
        "min_us": _get(latency, "slowest_rank", "min_us"),
        "max_us": _get(latency, "slowest_rank", "max_us"),
        "throughput_tokens_per_s": latency.get("throughput_tokens_per_s"),
        "phase_dispatch_us": _get(latency, "phases", "dispatch", "max_rank_median_us"),
        "phase_compute_us": _get(latency, "phases", "compute", "max_rank_median_us"),
        "phase_combine_us": _get(latency, "phases", "combine", "max_rank_median_us"),
        "kernel_dispatch_avg_us": _get(data, "kernel_profile", "dispatch", "avg_us"),
        "kernel_combine_avg_us": _get(data, "kernel_profile", "combine", "avg_us"),
        "check": correctness.get("status") if correctness else None,
        "stable": _get(data, "stability", "split_prefix_pass"),
    }


def collect(results_dir: Path) -> list[dict]:
    rows = []
    for case in read_cases(results_dir):
        case_id = case["id"]
        status_file = results_dir / f"ep-{case_id}.status"
        json_file = results_dir / f"ep-{case_id}.json"
        raw_status = status_file.read_text().strip() if status_file.exists() else None
        exit_code = int(raw_status) if raw_status and raw_status.lstrip("-").isdigit() else None
        metrics = {}
        if json_file.exists():
            try:
                metrics = parse_result(json.loads(json_file.read_text()))
            except (ValueError, AttributeError) as exc:
                metrics = {"parse_error": str(exc)}
        if raw_status == "skipped":
            status = "skipped"
        elif raw_status is None:
            status = "not run"
        elif exit_code == 0 and metrics.get("median_us") is not None:
            status = "ok"
        elif exit_code == 0:
            status = "no results"
        else:
            status = f"failed (exit {raw_status})"
        rows.append({**case, "status": status, "exit_code": exit_code, **metrics})
    return rows


def _fmt(value) -> str:
    return f"{value:,.2f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "–"


def _name(row: dict) -> str:
    if row["group"] == "layer":
        if row["comm"] == "megamoe":
            return "MSCCL++ MegaMoE (fused)"
        return f"{COMM_NAMES.get(row['comm'], row['comm'])} + FlashInfer (unfused)"
    return COMM_NAMES.get(row["comm"], row["comm"])


def _reference(rows: list[dict], row: dict) -> dict | None:
    return next((r for r in rows if r["group"] == row["group"] and r["comm"] == REFERENCE_COMM), None)


def _speedup(rows: list[dict], row: dict) -> str:
    """Other case's median divided by the MSCCL++ EP case's median; above 1 means it is slower."""
    ref = _reference(rows, row)
    if ref is row:
        return "baseline"
    ours = ref.get("median_us") if ref else None
    theirs = row.get("median_us")
    if not ours or not theirs:
        return "–"
    return f"{theirs / ours:.2f}×"


def _check(row: dict) -> str:
    return row.get("check") or "–"


def write_markdown(path: Path, rows: list[dict], versions: dict, common_args: str, ranks: str) -> None:
    lines = ["# Unified MoE/EP benchmark: MSCCL++ vs NCCL-EP vs DeepEP, unfused vs fused", ""]
    lines.append(
        f"{ranks} GPUs, `{common_args}`. Times are slowest-rank microseconds per MoE call "
        "(median and p95 over timed iterations), lower is better."
    )
    lines.append("")
    for group in dict.fromkeys(r["group"] for r in rows):
        group_rows = [r for r in rows if r["group"] == group]
        lines += [f"## {GROUP_TITLES.get(group, group)}", ""]
        lines += [f"Workload: `{w}`" for w in dict.fromkeys(r.get("workload", "") for r in group_rows)]
        lines.append("")
        if group == "layer":
            lines += [
                "| Implementation | Median | P95 | Tokens/s | vs MSCCL++ EP unfused | Check | Status |",
                "|---|--:|--:|--:|--:|---|---|",
            ]
            for r in group_rows:
                lines.append(
                    f"| {_name(r)} | **{_fmt(r.get('median_us'))}** | {_fmt(r.get('p95_us'))} "
                    f"| {_fmt(r.get('throughput_tokens_per_s'))} | {_speedup(group_rows, r)} "
                    f"| {_check(r)} | {r['status']} |"
                )
        else:
            lines += [
                "| Backend | Layout | Combine mode | Graph | Median | P95 | Dispatch kernels | Combine kernels "
                "| vs MSCCL++ EP | Check | Status |",
                "|---|---|---|---|--:|--:|--:|--:|--:|---|---|",
            ]
            for r in group_rows:
                lines.append(
                    f"| {_name(r)} | {r.get('layout') or '–'} | {r.get('combine_mode') or '–'} "
                    f"| {r.get('graph') or '–'} | **{_fmt(r.get('median_us'))}** | {_fmt(r.get('p95_us'))} "
                    f"| {_fmt(r.get('kernel_dispatch_avg_us'))} | {_fmt(r.get('kernel_combine_avg_us'))} "
                    f"| {_speedup(group_rows, r)} | {_check(r)} | {r['status']} |"
                )
        lines.append("")
    lines += [
        "Median and P95 are CUDA-event times of the slowest rank per iteration. Dispatch and Combine kernels "
        "are average GPU kernel times from a separate Kineto pass (`--profile-kernels`). "
        "The vs MSCCL++ EP columns divide the row's median by the MSCCL++ EP row's median in the same table; "
        "above 1 means the row is slower. Check is the `--check` numerical verification result. The fused "
        "MegaMoE row is skipped unless MSCCL++ is built with `MSCCLPP_BUILD_EXT_MEGAMOE=ON`.",
        "",
    ]
    if versions:
        lines += ["## Versions", "", "| Component | Version |", "|---|---|"]
        lines += [f"| {key} | {value} |" for key, value in versions.items()]
        lines.append("")
    path.write_text("\n".join(lines))


CSV_FIELDS = [
    "id", "group", "comm", "status", "exit_code", "ranks", "layer_backend", "layout", "combine_mode", "graph",
    "median_us", "p95_us", "mean_us", "min_us", "max_us", "throughput_tokens_per_s",
    "phase_dispatch_us", "phase_compute_us", "phase_combine_us",
    "kernel_dispatch_avg_us", "kernel_combine_avg_us", "check", "stable", "workload", "args",
]  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--common-args", default="")
    parser.add_argument("--versions-file", type=Path)
    args = parser.parse_args()

    rows = collect(args.results_dir)
    versions = {}
    if args.versions_file and args.versions_file.exists():
        versions = json.loads(args.versions_file.read_text())
    ranks = ", ".join(sorted({str(r["ranks"]) for r in rows if r.get("ranks")})) or "?"

    (args.results_dir / "results.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "common_args": args.common_args,
                "versions": versions,
                "results": rows,
            },
            indent=2,
        )
        + "\n"
    )
    with open(args.results_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(args.results_dir / "summary.md", rows, versions, args.common_args, ranks)
    print((args.results_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
