# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Deterministic CPU routing presets and uniform/ragged per-rank token volumes."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

import numpy as np

from .config import MoEBenchConfig


@dataclass(frozen=True)
class RoutingPlan:
    rank: int
    world_size: int
    active_tokens_per_rank: list[int]
    capacity_tokens: int
    topk_ids: np.ndarray
    topk_weights: np.ndarray

    @property
    def active_tokens(self) -> int:
        return self.active_tokens_per_rank[self.rank]

    def padded_ids(self) -> np.ndarray:
        if self.active_tokens == self.capacity_tokens:
            return self.topk_ids
        out = np.full((self.capacity_tokens, self.topk_ids.shape[1]), -1, dtype=np.int64)
        out[: self.active_tokens] = self.topk_ids
        return out

    def padded_weights(self) -> np.ndarray:
        if self.active_tokens == self.capacity_tokens:
            return self.topk_weights
        out = np.zeros((self.capacity_tokens, self.topk_weights.shape[1]), dtype=np.float32)
        out[: self.active_tokens] = self.topk_weights
        return out


def volume_amplitude(tokens_per_rank: int, volume: str, world_size: int) -> int:
    return max(1, tokens_per_rank // 4) if (volume == "ragged" and tokens_per_rank > 1 and world_size >= 2) else 0


def active_token_counts(tokens_per_rank: int, volume: str, world_size: int, seed: int, frame: int = 0) -> list[int]:
    delta = volume_amplitude(tokens_per_rank, volume, world_size)
    counts = np.full(world_size, tokens_per_rank, dtype=np.int64)
    if delta == 0:
        return counts.tolist()
    order = np.random.default_rng(np.random.SeedSequence([seed, 0, frame // 2])).permutation(world_size)
    if frame % 2:
        order = order[::-1]
    q = max(1, world_size // 4)
    counts[order[:q]] += delta
    counts[order[-q:]] -= delta
    return counts.tolist()


def _scale_counts(weights: list[float], total_routes: int, cap: int) -> list[int]:
    n = len(weights)
    total_w = float(sum(weights))
    if total_w <= 0:
        base, rem = divmod(total_routes, n)
        return [base + (1 if i < rem else 0) for i in range(n)]
    raw = [min(float(cap), float(w) * total_routes / total_w) for w in weights]
    counts = [min(cap, int(math.floor(v))) for v in raw]
    for i, w in enumerate(weights):
        if w > 0 and counts[i] == 0 and sum(counts) + 16 <= total_routes:
            counts[i] = min(16, cap)
    deficit = total_routes - sum(counts)
    if deficit > 0:
        order = sorted(range(n), key=lambda i: (raw[i] - counts[i], weights[i]), reverse=True)
        while deficit > 0:
            moved = False
            for i in order:
                if deficit and counts[i] < cap and weights[i] > 0:
                    step = min(deficit, cap - counts[i], 16 if deficit >= 16 else deficit)
                    counts[i] += step
                    deficit -= step
                    moved = True
            if not moved:
                for i in order:
                    if deficit and counts[i] < cap:
                        counts[i] += 1
                        deficit -= 1
    elif deficit < 0:
        excess = -deficit
        for i in sorted(range(n), key=counts.__getitem__, reverse=True):
            take = min(excess, counts[i])
            counts[i] -= take
            excess -= take
    return counts


def _profile_weights(cfg: MoEBenchConfig, local_e: int) -> list[float]:
    rng = random.Random(cfg.seed + cfg.frame)
    if cfg.routing == "lognormal":
        return [math.exp(rng.gauss(0.0, cfg.lognormal_sigma)) for _ in range(local_e * cfg.world_size)]
    weights: list[float] = []
    for r in range(cfg.world_size):
        if cfg.routing == "hot_experts":
            hot, empty = max(1, local_e // 16), local_e // 4
            rw = [
                35.0 * (1.0 + 0.3 * (hot - j)) if j < hot else (0.0 if j < hot + empty else 1.0 + (j % 4) * 0.5)
                for j in range(local_e)
            ]
        else:
            factor = 1.0 if cfg.routing == "zipf" else 1.0 / ((r + 1) ** 0.7)
            cut = max(1, int(local_e * (0.85 if cfg.routing == "zipf" else 0.8)))
            rw = [0.0 if j >= cut else factor / ((j + 1) ** cfg.zipf_alpha) for j in range(local_e)]
        rng.shuffle(rw)
        weights.extend(rw)
    return weights


def _gumbel_topk(rng: np.random.Generator, probs: np.ndarray, n: int, top_k: int) -> np.ndarray:
    pos = np.flatnonzero(probs > 0)
    log_p = np.log(probs[pos])
    out = np.empty((n, top_k), dtype=np.int64)
    for start in range(0, n, 1024):
        stop = min(start + 1024, n)
        scores = log_p[None, :] + rng.gumbel(size=(stop - start, len(pos)))
        top = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
        out[start:stop] = pos[np.take_along_axis(top, order, axis=1)]
    return out


def _locality_ids(
    rng: np.random.Generator, n: int, top_k: int, local_ids: np.ndarray, remote_ids: np.ndarray, frac: float
) -> np.ndarray:
    lc = np.clip(
        (rng.random((n, top_k)) < frac).sum(axis=1), max(0, top_k - len(remote_ids)), min(top_k, len(local_ids))
    )
    out = np.empty((n, top_k), dtype=np.int64)
    for i in range(n):
        c = int(lc[i])
        parts = ([rng.choice(local_ids, c, replace=False)] if c else []) + (
            [rng.choice(remote_ids, top_k - c, replace=False)] if top_k - c else []
        )
        row = np.concatenate(parts)
        rng.shuffle(row)
        out[i] = row
    return out


def _plan_replicas(est: np.ndarray, homes: list[list[int]], max_replicas: int) -> dict[int, tuple[int, float]]:
    """Copy experts from the busiest ranks to the idlest ones, moving just enough load to level each pair.

    Returns ``{rank: (expert, fraction of its load served by the replica)}`` with at most one replica per rank and
    per expert. Stops at ``max_replicas`` or when the busiest rank has nothing left to share.
    """
    loads = [float(est[experts].sum()) for experts in homes]
    plan: dict[int, tuple[int, float]] = {}
    copied: set[int] = set()
    while len(plan) < max_replicas:
        src = max(range(len(homes)), key=loads.__getitem__)
        free = [r for r in range(len(homes)) if r != src and r not in plan]
        sources = [e for e in homes[src] if e not in copied and est[e] > 0]
        if not free or not sources:
            break
        dst = min(free, key=loads.__getitem__)
        expert = max(sources, key=est.__getitem__)
        moved = min((loads[src] - loads[dst]) / 2, float(est[expert]))
        if moved <= 0.0:
            break
        plan[dst] = (expert, moved / float(est[expert]))
        copied.add(expert)
        loads[src] -= moved
        loads[dst] += moved
    return plan


def _place_experts(
    loads_per_expert: list[int] | list[float],
    world_size: int,
    experts_per_rank: int,
    seed: int,
    frame: int,
    placement_noise: float,
    max_replicas: int = 0,
) -> tuple[np.ndarray, dict[int, tuple[int, float]]]:
    """Map logical experts to LPT-balanced physical slots using noisy load estimates.

    Returns the home slot of every expert and ``{expert: (replica slot, fraction of its load)}``. Replicas use the
    last slot of a rank, which ``max_replicas > 0`` reserves on every rank.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4, frame]))
    w = np.asarray(loads_per_expert, dtype=np.float64)
    est = w * np.exp(rng.normal(0.0, placement_noise, size=w.size)) if placement_noise > 0.0 else w
    home_slots = experts_per_rank - int(max_replicas > 0)
    buckets: list[list[int]] = [[] for _ in range(world_size)]
    loads = [0.0] * world_size
    for idx in np.argsort(-est, kind="stable").tolist():
        dst = min((r for r in range(world_size) if len(buckets[r]) < home_slots), key=loads.__getitem__)
        buckets[dst].append(idx)
        loads[dst] += float(est[idx])
    plan = _plan_replicas(est, buckets, max_replicas)
    expert_map = np.empty(w.size, dtype=np.int64)
    replicas: dict[int, tuple[int, float]] = {}
    for out_rank, src_bucket in enumerate(rng.permutation(world_size).tolist()):
        slots = buckets[src_bucket]
        rng.shuffle(slots)
        for local_slot, logical_id in enumerate(slots):
            expert_map[logical_id] = out_rank * experts_per_rank + local_slot
        if src_bucket in plan:
            expert, fraction = plan[src_bucket]
            replicas[expert] = (out_rank * experts_per_rank + home_slots, fraction)
    return expert_map, replicas


def generate_routing(config: MoEBenchConfig, rank: int) -> RoutingPlan:
    """Generate deterministic per-rank routing IDs, normalized weights, and volume plan."""
    config.validate()
    if type(rank) is not int or not 0 <= rank < config.world_size:
        raise ValueError(f"rank must be in [0, {config.world_size})")
    world, experts, le, top_k = config.world_size, config.num_experts, config.experts_per_rank, config.top_k
    counts_by_rank = active_token_counts(config.tokens_per_rank, config.volume, world, config.seed, config.frame)
    cap = config.tokens_per_rank + volume_amplitude(config.tokens_per_rank, config.volume, world)
    kind, n = config.routing, counts_by_rank[rank]

    if kind in ("zipf", "zipf_skewed", "hot_experts", "lognormal"):
        total = sum(counts_by_rank)
        replicated = config.expert_placement == "replicated"
        max_replicas = max(1, round(world * config.replica_fraction)) if replicated else 0
        exp_counts = _scale_counts(_profile_weights(config, le - int(replicated)), total * top_k, total)
        route_ids = np.repeat(np.arange(len(exp_counts), dtype=np.int64), np.asarray(exp_counts, dtype=np.int64))
        if config.expert_placement != "default":
            expert_map, replicas = _place_experts(
                exp_counts, world, le, config.seed, config.frame, config.placement_noise, max_replicas
            )
            ends = np.cumsum(exp_counts)
            route_ids = expert_map[route_ids]
            for expert, (slot, fraction) in replicas.items():
                route_ids[ends[expert] - round(exp_counts[expert] * fraction) : ends[expert]] = slot
        all_ids = route_ids.reshape(top_k, total).T
        perm = np.random.default_rng(np.random.SeedSequence([config.seed, 2, config.frame])).permutation(total)
        start = sum(counts_by_rank[:rank])
        rank_ids = all_ids[perm][start : start + n].copy()
    else:
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 2, config.frame, rank]))
        owner = np.arange(experts) // le
        if kind == "balanced":
            rank_ids = _gumbel_topk(rng, np.full(experts, 1.0 / experts), n, top_k)
        elif kind == "hot_last_rank":
            probs = np.full(experts, (1.0 - config.hot_mass) / (experts - le))
            probs[owner == world - 1] = config.hot_mass / le
            rank_ids = _gumbel_topk(rng, probs, n, top_k)
        elif kind == "idle_half":
            probs = np.where((owner % 2) == 0, 1.0, 0.0)
            rank_ids = _gumbel_topk(rng, probs / probs.sum(), n, top_k)
        else:
            group = 1 if kind in ("local_heavy", "remote_heavy") else config.gpus_per_node
            first = (rank // group) * group
            is_local = (owner >= first) & (owner < first + group)
            frac = config.local_fraction if kind in ("local_heavy", "intra_node_heavy") else 1.0 - config.local_fraction
            rank_ids = _locality_ids(rng, n, top_k, np.flatnonzero(is_local), np.flatnonzero(~is_local), frac)

    w_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 3, config.frame, rank]))
    raw_w = w_rng.random((n, top_k)) + 0.25
    weights = (raw_w / raw_w.sum(axis=1, keepdims=True)).astype(np.float32)
    return RoutingPlan(rank, world, counts_by_rank, cap, rank_ids, weights)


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
