# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Deterministic CPU routing presets and uniform/ragged per-rank token volumes."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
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


def _profile_weights(cfg: MoEBenchConfig) -> list[float]:
    rng = random.Random(cfg.seed + cfg.frame)
    local_e = cfg.experts_per_rank
    if cfg.routing == "lognormal":
        return [math.exp(rng.gauss(0.0, cfg.lognormal_sigma)) for _ in range(cfg.num_experts)]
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


def _hotspot_pop(cfg: MoEBenchConfig) -> np.ndarray:
    w, le, strong, blk = cfg.world_size, cfg.experts_per_rank, cfg.routing == "strong_uneven", cfg.frame // 2
    pop = np.ones((w, cfg.num_experts), dtype=np.float64)
    order = np.random.default_rng(np.random.SeedSequence([cfg.seed, 1])).permutation(w)
    npers = max(1, min(4, w // 4 or 1))
    persistent, pool = order[:npers], (order[npers:] if len(order) > npers else order)
    nrot = max(1, min(3, len(pool)))
    rotating = pool[(nrot * blk + np.arange(nrot)) % len(pool)]
    dest = np.repeat(np.arange(w), le)
    pop *= np.where(
        np.arange(w)[:, None] // cfg.gpus_per_node == dest[None, :] // cfg.gpus_per_node, 3.0 if strong else 1.25, 1.0
    )
    pop[:, np.isin(dest, persistent)] *= 4.0 if strong else 1.8
    pop[:, persistent * le + (np.arange(len(persistent)) % le)] *= 3.0 if strong else 1.45
    pop[:, np.isin(dest, rotating)] *= (25.0 if blk % 2 else 13.0) if strong else 1.35
    pop[:, rotating * le + ((blk + np.arange(len(rotating))) % le)] *= 2.2 if strong else 1.15
    return pop


def load_route_file(path: str | Path, config: MoEBenchConfig, rank: int) -> RoutingPlan:
    """Load and validate a pre-generated ``(counts, ids, weights)`` ``.npz`` route frame."""
    with np.load(Path(path), allow_pickle=False) as archive:
        missing = [k for k in ("counts", "ids", "weights") if k not in archive]
        if missing:
            raise ValueError(f"Route file {path} missing required arrays: {', '.join(missing)}")
        counts = np.asarray(archive["counts"])
        ids = np.asarray(archive["ids"])
        weights = np.asarray(archive["weights"])

    if counts.ndim != 1 or counts.shape[0] != config.world_size or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError(
            f"route_file counts must be 1D int array of length {config.world_size}; got {counts.shape}/{counts.dtype}"
        )
    counts_i64 = counts.astype(np.int64, copy=False)
    if not (counts_i64 > 0).all():
        raise ValueError("route_file counts must be strictly positive for every rank")
    total_tokens = int(counts_i64.sum())
    expected_shape = (total_tokens, config.top_k)
    if ids.shape != expected_shape or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"route_file ids must be integer array of shape {expected_shape}; got {ids.shape}/{ids.dtype}")
    if weights.shape != expected_shape or not np.issubdtype(weights.dtype, np.floating):
        raise ValueError(
            f"route_file weights must be float array of shape {expected_shape}; got {weights.shape}/{weights.dtype}"
        )
    ids_i64 = ids.astype(np.int64, copy=False)
    weights_f32 = weights.astype(np.float32, copy=False)
    if not ((ids_i64 >= 0).all() and (ids_i64 < config.num_experts).all()):
        raise ValueError(f"route_file ids must lie in [0, {config.num_experts})")
    if config.top_k > 1 and not (np.diff(np.sort(ids_i64, axis=1), axis=1) > 0).all():
        raise ValueError("route_file ids contain duplicate experts within a token")
    if not (np.isfinite(weights_f32).all() and (weights_f32 > 0).all()):
        raise ValueError("route_file weights must be finite and strictly positive")
    if not np.allclose(weights_f32.sum(axis=1), 1.0, atol=1e-5, rtol=0.0):
        raise ValueError("route_file weights must sum to 1.0 per token")

    cap = int(counts_i64.max())
    if config.backend == "unfused" and config.comm == "nccl-ep" and config.comm_mode == "throughput" and cap % 2:
        raise ValueError(f"nccl-ep throughput requires even route_file capacity_tokens; got {cap}")
    offsets = np.cumsum(counts_i64)[:-1]
    rank_ids = np.split(ids_i64, offsets)[rank].copy()
    rank_weights = np.split(weights_f32, offsets)[rank].copy()
    return RoutingPlan(rank, config.world_size, counts_i64.tolist(), cap, rank_ids, rank_weights)


def generate_routing(config: MoEBenchConfig, rank: int) -> RoutingPlan:
    """Generate deterministic per-rank routing IDs, normalized weights, and volume plan."""
    config.validate()
    if type(rank) is not int or not 0 <= rank < config.world_size:
        raise ValueError(f"rank must be in [0, {config.world_size})")
    if config.route_file is not None:
        return load_route_file(config.route_file, config, rank)
    world, experts, le, top_k = config.world_size, config.num_experts, config.experts_per_rank, config.top_k
    counts_by_rank = active_token_counts(config.tokens_per_rank, config.volume, world, config.seed, config.frame)
    cap = config.tokens_per_rank + volume_amplitude(config.tokens_per_rank, config.volume, world)
    kind, n = config.routing, counts_by_rank[rank]

    if kind in ("zipf", "zipf_skewed", "hot_experts", "lognormal"):
        total = sum(counts_by_rank)
        exp_counts = _scale_counts(_profile_weights(config), total * top_k, total)
        all_ids = (
            np.repeat(np.arange(experts, dtype=np.int64), np.asarray(exp_counts, dtype=np.int64))
            .reshape(top_k, total)
            .T
        )
        perm = np.random.default_rng(np.random.SeedSequence([config.seed, 2, config.frame])).permutation(total)
        start = sum(counts_by_rank[:rank])
        rank_ids = all_ids[perm][start : start + n].copy()
    else:
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 2, config.frame, rank]))
        owner = np.arange(experts) // le
        if kind in ("weak_uneven", "strong_uneven"):
            pop = _hotspot_pop(config)[rank]
            rank_ids = _gumbel_topk(rng, pop / pop.sum(), n, top_k)
        elif kind in ("balanced", "even"):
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
