# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Realized [src][dst] per-GPU traffic matrix and expert load summaries."""

from __future__ import annotations

import numpy as np


def send_counts(ids, experts_per_rank: int, world_size: int) -> tuple[list[int], list[int]]:
    """Return one rank's ``(routes, distinct_tokens)`` sent to each destination GPU."""
    arr = np.asarray(ids.detach().cpu().numpy() if hasattr(ids, "detach") else ids, dtype=np.int64)
    valid = arr >= 0
    dest = np.where(valid, arr // experts_per_rank, -1)
    routes = np.bincount(dest[valid], minlength=world_size).astype(int)
    tokens = np.array([int((dest == peer).any(axis=1).sum()) for peer in range(world_size)], dtype=int)
    return routes.tolist(), tokens.tolist()


def traffic_summary(route_matrix: list[list[int]], token_matrix: list[list[int]], gpus_per_node: int) -> dict:
    world = len(route_matrix)
    per_rank = []
    for r in range(world):
        entry: dict[str, int] = {"rank": r}
        for direction, sent in (("sent", True), ("received", False)):
            for unit, mat in (("tokens", token_matrix), ("routes", route_matrix)):
                vals = [(p, mat[r][p] if sent else mat[p][r]) for p in range(world)]
                entry[f"{direction}_{unit}"] = sum(c for _, c in vals)
                entry[f"{direction}_remote_{unit}"] = sum(c for p, c in vals if p != r)
                entry[f"{direction}_cross_node_{unit}"] = sum(
                    c for p, c in vals if p // gpus_per_node != r // gpus_per_node
                )
        per_rank.append(entry)

    total = sum(sum(row) for row in route_matrix)
    recv = [e["received_routes"] for e in per_rank]
    same_gpu = sum(route_matrix[r][r] for r in range(world))
    same_node = sum(
        route_matrix[s][d] for s in range(world) for d in range(world) if s // gpus_per_node == d // gpus_per_node
    )
    mean = total / world if world else 0.0
    return {
        "gpus_per_node": gpus_per_node,
        "route_matrix": route_matrix,
        "token_matrix": token_matrix,
        "per_rank": per_rank,
        "same_gpu_route_fraction": same_gpu / total if total else 0.0,
        "same_node_route_fraction": same_node / total if total else 0.0,
        "idle_receivers": sum(c == 0 for c in recv),
        "busiest_receiver": max(range(world), key=recv.__getitem__) if world else 0,
        "received_routes_max_over_mean": (max(recv) / mean) if mean > 0 else 0.0,
    }


def load_summary(global_expert_counts: list[int], world_size: int) -> dict:
    le = len(global_expert_counts) // world_size
    per_rank = [sum(global_expert_counts[r * le : (r + 1) * le]) for r in range(world_size)]
    mean = sum(per_rank) / world_size if world_size else 0.0
    return {
        "assignments_per_expert": list(global_expert_counts),
        "assignments_per_rank": per_rank,
        "min_expert_routes": min(global_expert_counts, default=0),
        "max_expert_routes": max(global_expert_counts, default=0),
        "zero_experts": sum(c == 0 for c in global_expert_counts),
        "rank_max_over_mean": (max(per_rank) / mean) if mean > 0 else 0.0,
    }


def format_traffic_table(traffic: dict) -> str:
    lines = [
        f"Traffic per GPU ({traffic['gpus_per_node']} GPUs/node; tokens = copies per destination GPU)",
        f"{'Rank':>4} {'Sent tok':>10} {'remote':>8} {'x-node':>8} {'Recv tok':>10} {'remote':>8} {'x-node':>8} {'Recv rte':>10}",
    ]
    for e in traffic["per_rank"]:
        lines.append(
            f"{e['rank']:>4} {e['sent_tokens']:>10} {e['sent_remote_tokens']:>8} {e['sent_cross_node_tokens']:>8} "
            f"{e['received_tokens']:>10} {e['received_remote_tokens']:>8} {e['received_cross_node_tokens']:>8} {e['received_routes']:>10}"
        )
    lines.append(
        f"Same-GPU: {traffic['same_gpu_route_fraction']:.1%} | Same-node: {traffic['same_node_route_fraction']:.1%} | "
        f"Idle receivers: {traffic['idle_receivers']} | Busiest: rank {traffic['busiest_receiver']} ({traffic['received_routes_max_over_mean']:.2f}x mean)"
    )
    return "\n".join(lines)
