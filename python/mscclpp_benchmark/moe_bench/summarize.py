# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Summarize structured moe_bench JSON runs into results.json, results.csv, and summary.md."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import datetime
import json
from pathlib import Path
import statistics
from typing import Any

from .results import (
    between_run_diagnostics,
    format_stability,
    route_provenance_key,
    route_provenance_tag,
    series_label,
    workload_signature,
    workload_tag,
    write_json,
)

CSV_FIELDS = (
    "case",
    "status",
    "exit_code",
    "series",
    "backend",
    "comm",
    "comm_mode",
    "layout",
    "combine_mode",
    "compute",
    "routing",
    "volume",
    "tokens_per_rank",
    "world_size",
    "hidden",
    "intermediate",
    "num_experts",
    "top_k",
    "graph",
    "median_us",
    "p95_us",
    "throughput_tokens_per_s",
    "speedup_vs_baseline",
    "split_prefix_pass",
    "between_pair_pass",
    "correctness_status",
    "route_sha256",
)


def _fmt(val: Any, digits: int = 2) -> str:
    return f"{val:.{digits}f}" if isinstance(val, (int, float)) else "-"


def collect_runs(results_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Collect structured moe_bench JSON summaries and optional ``*.status`` files."""
    json_files = {
        p.stem: p for p in sorted(results_dir.glob("*.json")) if p.name not in ("results.json", "versions.json")
    }
    status_files = {p.stem: p for p in sorted(results_dir.glob("*.status"))}
    stems = sorted(set(json_files) | set(status_files))

    parsed: dict[str, dict] = {}
    versions: dict[str, str] = {}
    for stem, path in json_files.items():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and "config" in data and "latency" in data:
            parsed[stem] = data
            versions.update(data.get("metadata", {}).get("versions") or {})

    megamoe_recs = [d for d in parsed.values() if d["config"].get("backend") == "megamoe"]
    include_sm = len({d["config"].get("sm_margin") for d in megamoe_recs}) > 1
    include_im = len({d["config"].get("input_mode") for d in megamoe_recs}) > 1

    rows: list[dict[str, Any]] = []
    for stem in stems:
        exit_code = None
        if stem in status_files:
            raw_code = status_files[stem].read_text(encoding="utf-8").strip()
            exit_code = int(raw_code) if raw_code.lstrip("-").isdigit() else None
        data = parsed.get(stem)
        if data is None:
            status = f"failed (exit {exit_code})" if exit_code not in (None, 0) else "missing json"
            rows.append({"case": stem, "status": status, "exit_code": exit_code, "series": stem})
            continue
        cfg = data["config"]
        lat = data["latency"]["slowest_rank"]
        sig = workload_signature(data)
        wtag = workload_tag(sig)
        lbl = series_label(data, include_sm_margin=include_sm, include_input_mode=include_im)
        corr = data.get("correctness")
        prov = data.get("metadata", {}).get("provenance") or {}
        if exit_code is not None and exit_code != 0:
            status = f"failed (exit {exit_code})"
        else:
            status = "ok"
        rows.append(
            {
                "case": stem,
                "status": status,
                "exit_code": exit_code if exit_code is not None else 0,
                "series": lbl,
                "workload": wtag,
                "backend": cfg.get("backend"),
                "comm": cfg.get("comm") if cfg.get("backend") == "unfused" else "",
                "comm_mode": cfg.get("comm_mode") if cfg.get("backend") == "unfused" else "",
                "layout": cfg.get("effective_layout") if cfg.get("backend") == "unfused" else "",
                "combine_mode": cfg.get("combine_mode") if cfg.get("backend") == "unfused" else "",
                "compute": cfg.get("compute") if cfg.get("backend") == "unfused" else "",
                "routing": cfg.get("routing"),
                "volume": cfg.get("volume"),
                "tokens_per_rank": cfg.get("tokens_per_rank"),
                "world_size": sig[0],
                "hidden": sig[1],
                "intermediate": sig[2],
                "num_experts": sig[3],
                "top_k": sig[4],
                "graph": cfg.get("graph"),
                "median_us": float(lat["median_us"]),
                "p95_us": float(lat["p95_us"]),
                "throughput_tokens_per_s": float(data["latency"]["throughput_tokens_per_s"]),
                "split_prefix_pass": data.get("stability", {}).get("split_prefix_pass"),
                "between_pair_pass": None,
                "correctness_status": corr.get("status") if isinstance(corr, dict) else "not_run",
                "route_sha256": prov.get("route_sha256"),
                "_route_prov": route_provenance_key(data),
            }
        )
    return rows, versions


def _compute_between_run(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    cells: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["status"] == "ok" and row.get("median_us") is not None:
            key = (
                row.get("routing"),
                row.get("workload"),
                row["series"],
                row.get("tokens_per_rank"),
                row.get("_route_prov", "unverified"),
            )
            cells[key].append(row)
    summary: dict[str, dict[str, Any]] = {}
    for key, group in cells.items():
        med_d = between_run_diagnostics([r["median_us"] for r in group])
        p95_d = between_run_diagnostics([r["p95_us"] for r in group])
        for r in group:
            r["between_pair_pass"] = med_d["between_pair_pass"]
        if len(group) >= 2:
            cell_id = f"{key[0]} | {key[1]} | {key[2]} | T={key[3]} | {route_provenance_tag(key[4])}"
            summary[cell_id] = {"median": med_d, "p95": p95_d}
    return summary


def _pick_baseline(group: list[dict[str, Any]], baseline: str | None) -> float | None:
    ok_rows = [r for r in group if r["status"] == "ok" and r.get("median_us")]
    if not ok_rows:
        return None
    if baseline is not None:
        matches = [r["median_us"] for r in ok_rows if baseline in r["series"] or baseline == r.get("backend")]
        return statistics.median(matches) if matches else None
    mscclpp = [r["median_us"] for r in ok_rows if r.get("comm") == "mscclpp-ep"]
    if mscclpp:
        return statistics.median(mscclpp)
    return ok_rows[0]["median_us"]


def summarize_directory(
    results_dir: Path,
    *,
    baseline: str | None = None,
    versions_file: Path | None = None,
) -> dict[str, Any]:
    """Generate ``results.json``, ``results.csv``, and ``summary.md`` inside ``results_dir``."""
    rows, detected_versions = collect_runs(results_dir)
    versions: dict[str, str] = {}
    if versions_file and versions_file.exists():
        versions.update(json.loads(versions_file.read_text(encoding="utf-8")))
    versions.update(detected_versions)

    between_run = _compute_between_run(rows)

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get("routing") or "failed"), str(row.get("workload") or "-"))].append(row)

    md_lines = [
        "# Unified MoE Benchmark Summary",
        "",
        "Slowest-rank latency in microseconds (lower is better). Speedup is `baseline_median / series_median` (`>1.00x` is faster than baseline).",
        "",
    ]
    for (routing, workload), grp in sorted(groups.items()):
        # Compute speedup per (tokens, route_provenance) so incompatible route frames are never compared.
        by_tok_prov: dict[tuple[Any, str], list[dict[str, Any]]] = defaultdict(list)
        provs_per_tok: dict[Any, set[str]] = defaultdict(set)
        for r in grp:
            rprov = r.get("_route_prov", "unverified")
            by_tok_prov[(r.get("tokens_per_rank"), rprov)].append(r)
            if r["status"] == "ok":
                provs_per_tok[r.get("tokens_per_rank")].add(rprov)
        for tok_grp in by_tok_prov.values():
            base_med = _pick_baseline(tok_grp, baseline)
            for r in tok_grp:
                if base_med and r["status"] == "ok" and r.get("median_us"):
                    r["speedup_vs_baseline"] = base_med / r["median_us"]
                else:
                    r["speedup_vs_baseline"] = None

        heading = f"## Routing: `{routing}` ({workload})" if workload != "-" else f"## {routing}"
        md_lines.extend(
            [
                heading,
                "",
                "| Series | Tokens | Median (us) | P95 (us) | Throughput (tok/s) | Speedup | Stability | Correctness | Status |",
                "|---|--:|--:|--:|--:|--:|---|---|---|",
            ]
        )
        for r in sorted(grp, key=lambda x: (x.get("tokens_per_rank") or 0, x.get("_route_prov", ""), x["series"])):
            sp = f"{r['speedup_vs_baseline']:.2f}x" if isinstance(r.get("speedup_vs_baseline"), (int, float)) else "-"
            tp = (
                f"{r['throughput_tokens_per_s']:,.1f}"
                if isinstance(r.get("throughput_tokens_per_s"), (int, float))
                else "-"
            )
            series_disp = r["series"]
            if len(provs_per_tok.get(r.get("tokens_per_rank"), set())) > 1 and r["status"] == "ok":
                series_disp = f"{series_disp} [{route_provenance_tag(r.get('_route_prov', 'unverified'))}]"
            md_lines.append(
                f"| {series_disp} | {r.get('tokens_per_rank') or '-'} | {_fmt(r.get('median_us'))} "
                f"| {_fmt(r.get('p95_us'))} | {tp} | {sp} "
                f"| {format_stability(r.get('split_prefix_pass'), r.get('between_pair_pass'))} "
                f"| {r.get('correctness_status', '-')} | {r['status']} |"
            )
        md_lines.append("")

    if versions:
        md_lines.extend(["## Installed Versions", "", "| Package | Version |", "|---|---|"])
        md_lines.extend(f"| {k} | {v} |" for k, v in sorted(versions.items()))
        md_lines.append("")

    clean_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "versions": versions,
        "between_run": between_run,
        "results": clean_rows,
    }
    write_json(results_dir / "results.json", payload)
    with (results_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(clean_rows)
    md_text = "\n".join(md_lines)
    (results_dir / "summary.md").write_text(md_text, encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path, help="Directory containing moe_bench JSON/status files")
    parser.add_argument("--baseline", default=None, help="Series substring or backend name for speedup baseline")
    parser.add_argument("--versions-file", type=Path, default=None, help="Optional versions.json file")
    args = parser.parse_args(argv)
    summarize_directory(args.results_dir, baseline=args.baseline, versions_file=args.versions_file)
    print((args.results_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
