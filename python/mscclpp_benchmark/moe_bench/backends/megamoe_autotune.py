# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Staged online W4A8 policy autotuner and profile exporter for MegaMoE in moe_bench."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import date
import gc
import json
from pathlib import Path
import statistics
from typing import Any, Callable, Sequence

DEFAULT_SM100_OPTIN_SHARED_BYTES = 232448
_DISPATCH_CHUNKS = (4096, 3072, 2560, 2048, 1024, 512)
_CACHE_MODES = (
    (False, False),
    (True, False),
    (False, True),
)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def estimate_w4a8_shared_bytes(config: Any) -> int:
    """Estimate ``sizeof(KernelSharedStorage<WeightDtype::Mxfp4, Types>)`` in bytes."""
    tile_n = config.tile_n
    tile_k = config.tile_k
    load_stages = config.load_stages
    cluster_size = config.cluster_size
    epilogue_tokens = config.epilogue_tokens
    dispatch_chunk = config.dispatch_chunk
    dispatch_warps = config.dispatch_warps
    dispatch_stages = config.dispatch_stages

    activation_stages = config.activation_stages or load_stages
    eff_n = 240 if tile_n == 256 else tile_n
    cta_n = eff_n // cluster_size
    num_sfb_atoms = (tile_n + 127) // 128
    scale_cols = (tile_k // 32) * (1 + num_sfb_atoms)
    accum_stages = max(1, min(3, (512 - scale_cols) // eff_n))

    weight_stage_bytes = 128 * tile_k + 512 * (tile_k // 128)
    activation_stage_bytes = cta_n * tile_k + 512 * num_sfb_atoms * (tile_k // 128)
    offset = _align_up(weight_stage_bytes * load_stages + activation_stage_bytes * activation_stages, 128)
    offset += 16 * load_stages
    offset += 16 * accum_stages
    offset += 4
    offset = _align_up(offset, 8) + 8
    offset = _align_up(offset, 128)
    offset += _align_up(272 * epilogue_tokens, 128)
    offset = _align_up(offset, 128)

    eff_dispatch_stages = (
        2 if (dispatch_stages == 1 and dispatch_warps == 2 and dispatch_chunk >= 4096) else dispatch_stages
    )
    req_scale = ((dispatch_chunk // 32) + 15) // 16 * 16
    scale_stage = max(128, req_scale)
    disp = dispatch_warps * eff_dispatch_stages * dispatch_chunk
    disp = _align_up(disp, 8) + dispatch_warps * eff_dispatch_stages * 8
    disp = _align_up(disp, 128) + dispatch_warps * eff_dispatch_stages * scale_stage
    disp += 2 * dispatch_warps * 4
    offset += _align_up(disp, 128)
    offset = _align_up(offset, 8) + 8
    return _align_up(offset, 1024)


def estimate_w8a16_shared_bytes(config: Any) -> int:
    """Estimate ``sizeof(KernelSharedStorage<WeightDtype::Mxfp8, W8A16CollectiveTypesT<false>>)`` in bytes."""
    tile_n = config.tile_n
    load_stages = config.load_stages
    transform_stages = config.transform_stages
    accum_stages = config.accum_stages
    dispatch_chunk = config.dispatch_chunk
    dispatch_stages = config.dispatch_stages

    tensors = _align_up(16384 * load_stages, 1024) + tile_n * 128 * load_stages + 512 * load_stages
    offset = _align_up(tensors, 1024)
    offset += 16 * (2 * load_stages + transform_stages + accum_stages)
    offset += 4
    offset = _align_up(offset, 8) + 8
    offset = _align_up(offset, 128)
    offset += _align_up(272 * 32, 128)
    offset = _align_up(offset, 128)

    req_scale = ((dispatch_chunk // 32) + 15) // 16 * 16
    scale_stage = max(128, req_scale)
    disp = 4 * dispatch_stages * dispatch_chunk
    disp = _align_up(disp, 8) + 4 * dispatch_stages * 8
    disp = _align_up(disp, 128) + 4 * dispatch_stages * scale_stage
    disp += 2 * 4 * 4
    offset += _align_up(disp, 128)
    return _align_up(offset, 1024)


def estimate_shared_bytes(config: Any) -> int:
    if hasattr(config, "transform_stages"):
        return estimate_w8a16_shared_bytes(config)
    return estimate_w4a8_shared_bytes(config)


def max_load_stages(base: Any, max_shared_bytes: int = DEFAULT_SM100_OPTIN_SHARED_BYTES) -> int | None:
    """Return the largest ``load_stages`` whose dynamic SMEM fits in ``max_shared_bytes``."""
    upper = 6 if hasattr(base, "transform_stages") else 10
    for stages in range(upper, 1, -1):
        cand = replace(base, load_stages=stages)
        if estimate_shared_bytes(cand) <= max_shared_bytes:
            return stages
    return None


def _supports_offload(config: Any) -> bool:
    return (
        config.dispatch_warps >= 4
        and config.epilogue_tokens == 32
        and config.epilogue_warps == 4
        and config.num_warps - (config.epilogue_warps + 4 + config.dispatch_warps) >= 4
    )


def _best_chunk_config(
    config_cls: type,
    *,
    tile_n: int,
    tile_k: int,
    hidden: int,
    dispatch_warps: int,
    dispatch_stages: int,
    fixed_token_count: bool,
    max_shared_bytes: int,
    prefer_large_chunk: bool = False,
) -> Any | None:
    best = None
    best_rank = None
    for chunk in _DISPATCH_CHUNKS:
        if chunk > hidden or chunk % tile_k != 0:
            continue
        probe = config_cls(
            tile_n=tile_n,
            tile_k=tile_k,
            load_stages=2,
            dispatch_chunk=chunk,
            dispatch_warps=dispatch_warps,
            dispatch_stages=dispatch_stages,
            fixed_token_count=fixed_token_count,
        )
        stages = max_load_stages(probe, max_shared_bytes)
        if stages is None:
            continue
        exact_div = int(hidden % chunk == 0)
        rank = (exact_div, chunk, stages) if prefer_large_chunk else (stages, exact_div, chunk)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = replace(probe, load_stages=stages)
    return best


def _split_stage_config(base: Any, max_shared_bytes: int) -> Any | None:
    """Add one weight stage to ``base``, giving up as few activation stages as needed to fit SMEM."""
    for stages in range(base.load_stages, 1, -1):
        cand = replace(base, load_stages=base.load_stages + 1, activation_stages=stages)
        if estimate_shared_bytes(cand) <= max_shared_bytes:
            return cand
    return None


def _dedupe(items: list[Any]) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for item in items:
        if item is not None and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def stage1_skeleton_candidates(
    config_cls: type,
    hidden: int,
    *,
    fixed_token_count: bool,
    max_shared_bytes: int = DEFAULT_SM100_OPTIN_SHARED_BYTES,
) -> list[Any]:
    """Generate SMEM-pruned core tile/pipeline skeletons covering N128, N192, N208, and N256 (Eff240)."""
    common = dict(hidden=hidden, fixed_token_count=fixed_token_count, max_shared_bytes=max_shared_bytes)
    raw = [
        config_cls(),
        _best_chunk_config(config_cls, tile_n=128, tile_k=128, dispatch_warps=4, dispatch_stages=1, **common),
        _best_chunk_config(config_cls, tile_n=128, tile_k=128, dispatch_warps=2, dispatch_stages=2, **common),
        _best_chunk_config(config_cls, tile_n=128, tile_k=256, dispatch_warps=4, dispatch_stages=1, **common),
        _best_chunk_config(config_cls, tile_n=192, tile_k=128, dispatch_warps=4, dispatch_stages=1, **common),
        _best_chunk_config(
            config_cls, tile_n=192, tile_k=128, dispatch_warps=4, dispatch_stages=1, prefer_large_chunk=True, **common
        ),
        _best_chunk_config(
            config_cls, tile_n=208, tile_k=128, dispatch_warps=4, dispatch_stages=1, prefer_large_chunk=True, **common
        ),
        _best_chunk_config(config_cls, tile_n=256, tile_k=128, dispatch_warps=4, dispatch_stages=2, **common),
        _best_chunk_config(config_cls, tile_n=256, tile_k=128, dispatch_warps=4, dispatch_stages=1, **common),
    ]
    # N128 already fits eight stages of both rings; only wider tiles are short of weight stages.
    wide = [c for c in raw if c is not None and c.tile_n > 128]
    return _dedupe(raw + [_split_stage_config(c, max_shared_bytes) for c in wide])


def _best_w8a16_chunk_config(
    config_cls: type,
    *,
    tile_n: int,
    transform_stages: int,
    accum_stages: int,
    hidden: int,
    dispatch_stages: int,
    fixed_token_count: bool,
    max_shared_bytes: int,
    prefer_large_chunk: bool = False,
) -> Any | None:
    row_bytes = hidden * 2
    best = None
    best_rank = None
    for chunk in _DISPATCH_CHUNKS:
        if chunk > row_bytes:
            continue
        probe = config_cls(
            tile_n=tile_n,
            load_stages=2,
            transform_stages=transform_stages,
            accum_stages=accum_stages,
            dispatch_chunk=chunk,
            dispatch_stages=dispatch_stages,
            fixed_token_count=fixed_token_count,
        )
        stages = max_load_stages(probe, max_shared_bytes)
        if stages is None:
            continue
        exact_div = int(row_bytes % chunk == 0)
        rank = (exact_div, chunk, stages) if prefer_large_chunk else (stages, exact_div, chunk)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = replace(probe, load_stages=stages)
    return best


def stage1_w8a16_skeleton_candidates(
    config_cls: type,
    hidden: int,
    *,
    fixed_token_count: bool,
    max_shared_bytes: int = DEFAULT_SM100_OPTIN_SHARED_BYTES,
) -> list[Any]:
    """Generate SMEM/TMEM-pruned W8A16 skeletons covering N128, N160, and N192."""
    common = dict(hidden=hidden, fixed_token_count=fixed_token_count, max_shared_bytes=max_shared_bytes)
    raw = [
        config_cls(),
        _best_w8a16_chunk_config(
            config_cls, tile_n=128, transform_stages=4, accum_stages=2, dispatch_stages=2, **common
        ),
        _best_w8a16_chunk_config(
            config_cls, tile_n=128, transform_stages=2, accum_stages=3, dispatch_stages=2, **common
        ),
        _best_w8a16_chunk_config(
            config_cls, tile_n=160, transform_stages=3, accum_stages=2, dispatch_stages=2, **common
        ),
        _best_w8a16_chunk_config(
            config_cls, tile_n=160, transform_stages=3, accum_stages=2, dispatch_stages=1, **common
        ),
        _best_w8a16_chunk_config(
            config_cls, tile_n=192, transform_stages=2, accum_stages=2, dispatch_stages=1, **common
        ),
        _best_w8a16_chunk_config(
            config_cls,
            tile_n=192,
            transform_stages=2,
            accum_stages=2,
            dispatch_stages=2,
            prefer_large_chunk=True,
            **common,
        ),
    ]
    return _dedupe(raw)


def _balanced_variants(config: Any) -> list[Any]:
    # W4A8 N208 and the 240-row N256 cap are not divisible by 32.
    alignments = (16,) if config.tile_n in (208, 256) else (32, 16)
    return [replace(config, balanced_token_tiles=True, balanced_token_alignment=a) for a in alignments]


def stage2_scheduler_candidates(
    winner: Any,
    *,
    runner_ups: Sequence[Any] = (),
) -> list[Any]:
    """Enumerate all valid scheduler flag combinations on ``winner`` and the usual best ones on ``runner_ups``."""
    variants = [replace(winner, balanced_token_tiles=False), *_balanced_variants(winner)]
    if hasattr(winner, "offload_output_store") and _supports_offload(winner):
        variants = [replace(c, offload_output_store=off) for c in variants for off in (False, True)]
    cands = [
        replace(c, spread_cluster_scheduling=spr, dynamic_scheduling=dyn)
        for c in variants
        for spr in (False, True)
        for dyn in (False, True)
    ]
    for runner_up in runner_ups:
        if hasattr(runner_up, "offload_output_store"):
            runner_up = replace(runner_up, offload_output_store=_supports_offload(runner_up))
        cands.extend(
            replace(c, spread_cluster_scheduling=True, dynamic_scheduling=dyn)
            for c in _balanced_variants(runner_up)
            for dyn in (False, True)
        )
    return _dedupe([c for c in cands if c != winner])


def stage3_cache_candidates(winner: Any) -> list[Any]:
    """Enumerate all valid (L2 weight cache policy) x (task order) combinations on top of ``winner``."""
    base = (winner.cache_weights, winner.adaptive_cache_weights, winner.expert_major_tasks)
    return _dedupe(
        [
            replace(
                winner,
                cache_weights=cache_w,
                adaptive_cache_weights=adapt_w,
                expert_major_tasks=em,
            )
            for cache_w, adapt_w in _CACHE_MODES
            for em in (False, True)
            if (cache_w, adapt_w, em) != base
        ]
    )


def format_kernel_label(config: Any) -> str:
    """Compact human-readable label summarizing one ``W4A8KernelConfig`` or ``W8A16KernelConfig``."""
    if hasattr(config, "transform_stages"):
        parts = [
            f"N{config.tile_n}",
            f"ls{config.load_stages}",
            f"ts{config.transform_stages}",
            f"as{config.accum_stages}",
            f"dc{config.dispatch_chunk}",
            f"ds{config.dispatch_stages}",
        ]
    else:
        parts = [
            f"N{config.tile_n}",
            f"k{config.tile_k}",
            f"s{config.load_stages}" + (f"/{config.activation_stages}" if config.activation_stages else ""),
            f"dc{config.dispatch_chunk}",
            f"dw{config.dispatch_warps}",
            f"ds{config.dispatch_stages}",
        ]
    if config.fixed_token_count:
        parts.append("fixed")
    if config.balanced_token_tiles:
        parts.append(f"bal{config.balanced_token_alignment}")
    if getattr(config, "offload_output_store", False):
        parts.append("off")
    if config.spread_cluster_scheduling:
        parts.append("spr")
    if config.dynamic_scheduling:
        parts.append("dyn")
    if config.cache_weights:
        parts.append("cache")
    elif config.adaptive_cache_weights:
        parts.append("adapt")
    if config.expert_major_tasks:
        parts.append("em")
    if getattr(config, "bulk_reduce_combine", False):
        parts.append("bulk_red")
    return " ".join(parts)


def run_staged_search(
    *,
    config_cls: type,
    hidden: int,
    fixed_token_count: bool,
    evaluate_batch: Callable[[int, list[Any]], list[dict[str, Any]]],
    max_shared_bytes: int = DEFAULT_SM100_OPTIN_SHARED_BYTES,
    runner_up_margin: float = 0.05,
    is_w8a16: bool = False,
) -> tuple[Any, list[dict[str, Any]]]:
    """Run 3-stage coordinate search and return ``(best_config, all_records)``."""
    records: list[dict[str, Any]] = []
    measured: dict[Any, dict[str, Any]] = {}

    def _run_stage(stage: int, candidates: list[Any]) -> None:
        pending = [c for c in candidates if c not in measured]
        if not pending:
            return
        for rec in evaluate_batch(stage, pending):
            records.append(rec)
            measured[rec["_config"]] = rec

    def _ok_sorted(pool: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        src = records if pool is None else pool
        return sorted((r for r in src if r["status"] == "ok"), key=lambda r: r["median_us"])

    stage1_fn = stage1_w8a16_skeleton_candidates if is_w8a16 else stage1_skeleton_candidates
    s1 = stage1_fn(config_cls, hidden, fixed_token_count=fixed_token_count, max_shared_bytes=max_shared_bytes)
    _run_stage(1, s1)
    ok1 = _ok_sorted()
    if not ok1:
        kind = "W8A16" if is_w8a16 else "W4A8"
        raise RuntimeError(f"MegaMoE autotune failed: no valid {kind} candidate succeeded in stage 1")

    # Tile sizes rank differently once the scheduler flags are on, so keep the best config of every close one.
    best_per_tile: dict[int, Any] = {}
    for rec in ok1:
        if rec["median_us"] <= ok1[0]["median_us"] * (1.0 + runner_up_margin):
            best_per_tile.setdefault(rec["_config"].tile_n, rec["_config"])
    winner, *runner_ups = best_per_tile.values()

    s2 = stage2_scheduler_candidates(winner, runner_ups=runner_ups)
    _run_stage(2, s2)
    best2 = _ok_sorted()[0]

    s3 = stage3_cache_candidates(best2["_config"])
    _run_stage(3, s3)
    best_rec = _ok_sorted()[0]

    public_records = [{k: v for k, v in rec.items() if k != "_config"} for rec in records]
    public_records.sort(key=lambda r: (r["status"] != "ok", r["median_us"] if r["median_us"] is not None else 1e30))
    return best_rec["_config"], public_records


def _dist_all_gather(world_size: int, obj: Any) -> list[Any]:
    if world_size == 1:
        return [obj]
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        out = [None] * world_size
        dist.all_gather_object(out, obj)
        return out
    return [obj]


def _dist_barrier(world_size: int, bootstrap: Any) -> None:
    if world_size <= 1:
        return
    if bootstrap is not None:
        bootstrap.barrier()
        return
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _precompile_batch(
    candidates: list[Any],
    *,
    compile_kernel: Callable[..., Any],
    cache_dir: str | None,
    rank: int,
    world_size: int,
    local_rank: int,
    local_world_size: int,
    bootstrap: Any,
) -> tuple[dict[Any, Any], dict[Any, str]]:
    """Compile distinct candidates in parallel across ranks/nodes, then load all from cache."""
    errors: dict[int, str] = {}

    def _try_compile(idx: int) -> None:
        if idx in errors:
            return
        try:
            compile_kernel(candidates[idx], cache_dir=cache_dir)
        except Exception as exc:
            errors[idx] = f"rank {rank}: {type(exc).__name__}: {exc}"

    # Pass 1 spreads builds across all ranks (maximizes parallelism on shared caches).
    for idx in range(rank, len(candidates), max(1, world_size)):
        _try_compile(idx)
    _dist_barrier(world_size, bootstrap)

    # Pass 2 fills any node-local cache misses in parallel across GPUs on this node.
    for idx in range(local_rank, len(candidates), max(1, local_world_size)):
        _try_compile(idx)
    _dist_barrier(world_size, bootstrap)

    compiled: dict[Any, Any] = {}
    for idx, cfg in enumerate(candidates):
        if idx in errors:
            continue
        try:
            compiled[cfg] = compile_kernel(cfg, cache_dir=cache_dir)
        except Exception as exc:
            errors[idx] = f"rank {rank}: {type(exc).__name__}: {exc}"

    gathered = _dist_all_gather(world_size, errors)
    merged_errors: dict[Any, str] = {}
    for rank_errs in gathered:
        for idx, msg in rank_errs.items():
            merged_errors.setdefault(candidates[idx], msg)
    for cfg in merged_errors:
        compiled.pop(cfg, None)
    return compiled, merged_errors


def _time_candidate(
    *,
    mm: Any,
    mm_config: Any,
    bench_config: Any,
    communicator: Any,
    bootstrap: Any,
    weights: list[Any],
    raw_inputs: Any,
    ids: Any,
    scores: Any,
    output: Any,
    active_tokens: int,
    compiled_kernel: Any,
    device: Any,
    rank: int,
    world_size: int,
    l2_buf: Any,
) -> tuple[float | None, float | None, int | None, int | None, str | None]:
    import torch

    stream = torch.cuda.current_stream(device)
    ctx = None
    graph = None
    err: str | None = None
    try:
        ctx = mm.MegaMoE(mm_config, communicator, *weights, stream=stream, kernel=compiled_kernel)
        active_in = raw_inputs[:active_tokens]
        if bench_config.input_mode == "direct":
            direct = ctx.input_view(active_tokens)
            direct.copy_(active_in)
            active_in = direct

        use_graph = bench_config.graph == "layer"
        batch = bench_config.effective_graph_batch if use_graph else 1
        if use_graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(batch):
                    ctx(active_in, ids, scores, output=output, stream=stream)
            torch.cuda.synchronize(device)

        warmup = min(bench_config.warmup, 5)
        if bench_config.warmup > 0:
            warmup = max(warmup, 2)
        iters = min(bench_config.iterations, 15)
        if bench_config.iterations >= 5:
            iters = max(iters, 5)

        ev_pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
        for ev0, ev1 in ev_pairs:
            ev0.record(stream)
            ev1.record(stream)
        stream.synchronize()

        for _ in range(warmup):
            if use_graph:
                graph.replay()
            else:
                ctx(active_in, ids, scores, output=output, stream=stream)
        stream.synchronize()
        _dist_barrier(world_size, bootstrap)

        if use_graph and bench_config.graph_timing == "steady-state":
            graph.replay()

        for ev0, ev1 in ev_pairs:
            if bench_config.flush_l2 and l2_buf is not None:
                l2_buf.zero_()
            ev0.record(stream)
            if use_graph:
                graph.replay()
            else:
                ctx(active_in, ids, scores, output=output, stream=stream)
            ev1.record(stream)
        stream.synchronize()

        local_us = [ev0.elapsed_time(ev1) * 1000.0 / batch for ev0, ev1 in ev_pairs]
        cta_count = getattr(ctx, "cta_count", None)
        shared_bytes = getattr(ctx, "shared_bytes", None)
    except Exception as exc:
        err = f"rank {rank}: {type(exc).__name__}: {exc}"
        local_us = None
        cta_count = None
        shared_bytes = None
    finally:
        torch.cuda.synchronize(device)
        _dist_barrier(world_size, bootstrap)
        if graph is not None:
            graph.reset()
        graph = None
        ctx = None
        gc.collect()
        _dist_barrier(world_size, bootstrap)

    all_res = _dist_all_gather(world_size, {"err": err, "us": local_us})
    errs = [r["err"] for r in all_res if r["err"] is not None]
    if errs:
        return None, None, cta_count, shared_bytes, errs[0]

    n = len(all_res[0]["us"])
    slowest = sorted(max(r["us"][i] for r in all_res) for i in range(n))
    med = statistics.median(slowest)
    p95_idx = (len(slowest) - 1) * 0.95
    lo = int(p95_idx)
    p95 = slowest[lo] + (slowest[min(lo + 1, len(slowest) - 1)] - slowest[lo]) * (p95_idx - lo)
    return med, p95, cta_count, shared_bytes, None


def autotune_megamoe_kernel(
    *,
    mm: Any,
    mm_config: Any,
    bench_config: Any,
    communicator: Any,
    bootstrap: Any,
    weights: list[Any],
    raw_inputs: Any,
    ids: Any,
    scores: Any,
    output: Any,
    active_tokens: int,
    device: Any,
    rank: int,
) -> tuple[Any, list[dict[str, Any]]]:
    """Run distributed 3-stage W4A8 or W8A16 autotuning and return ``(best_compiled_kernel, records)``."""
    import torch

    is_w8 = bool(mm_config.is_w8a16)
    kind = "W8A16" if is_w8 else "W4A8"
    config_cls = mm.W8A16KernelConfig if is_w8 else mm.W4A8KernelConfig

    world_size = bench_config.world_size
    local_world = bench_config.gpus_per_node
    local_rank = rank % max(1, local_world)

    local_smem = int(torch.cuda.get_device_properties(device).shared_memory_per_block_optin)
    max_shared_bytes = min(_dist_all_gather(world_size, local_smem))
    l2_buf = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device) if bench_config.flush_l2 else None

    compiled_map: dict[Any, Any] = {}
    if rank == 0:
        header = f"Exploring {kind} policies" if is_w8 else f"No matching profile JSON entry; exploring {kind} policies"
        print(
            f"[MegaMoE autotune] {header} "
            f"(H={mm_config.hidden}, I={mm_config.intermediate}, T={mm_config.max_tokens}, "
            f"E_local={mm_config.local_experts}, top_k={mm_config.top_k}, sm_margin={mm_config.sm_margin})...",
            flush=True,
        )

    def _evaluate_batch(stage: int, batch: list[Any]) -> list[dict[str, Any]]:
        if rank == 0:
            print(f"[MegaMoE autotune] Stage {stage}: compiling/evaluating {len(batch)} candidates...", flush=True)
        stage_compiled, compile_errs = _precompile_batch(
            batch,
            compile_kernel=mm.compile_kernel,
            cache_dir=bench_config.cache_dir,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            local_world_size=local_world,
            bootstrap=bootstrap,
        )
        compiled_map.update(stage_compiled)

        out_recs: list[dict[str, Any]] = []
        for cfg in batch:
            label = format_kernel_label(cfg)
            est_smem = estimate_shared_bytes(cfg)
            if cfg in compile_errs:
                rec = {
                    "_config": cfg,
                    "stage": stage,
                    "label": label,
                    "config": asdict(cfg),
                    "status": "compile_error",
                    "median_us": None,
                    "p95_us": None,
                    "cta_count": None,
                    "shared_bytes": est_smem,
                    "error": compile_errs[cfg],
                }
                if rank == 0:
                    print(f"  [stage {stage}] {label:<44s} COMPILE ERROR: {compile_errs[cfg]}", flush=True)
                out_recs.append(rec)
                continue

            med, p95, ctas, shared_bytes, err = _time_candidate(
                mm=mm,
                mm_config=mm_config,
                bench_config=bench_config,
                communicator=communicator,
                bootstrap=bootstrap,
                weights=weights,
                raw_inputs=raw_inputs,
                ids=ids,
                scores=scores,
                output=output,
                active_tokens=active_tokens,
                compiled_kernel=compiled_map[cfg],
                device=device,
                rank=rank,
                world_size=world_size,
                l2_buf=l2_buf,
            )
            rec = {
                "_config": cfg,
                "stage": stage,
                "label": label,
                "config": asdict(cfg),
                "status": "ok" if err is None else "runtime_error",
                "median_us": med,
                "p95_us": p95,
                "cta_count": ctas,
                "shared_bytes": shared_bytes if shared_bytes is not None else est_smem,
                "error": err,
            }
            if rank == 0:
                if err is None:
                    print(f"  [stage {stage}] {label:<44s} median={med:7.2f} us  p95={p95:7.2f} us", flush=True)
                else:
                    print(f"  [stage {stage}] {label:<44s} ERROR: {err}", flush=True)
            out_recs.append(rec)
        return out_recs

    best_cfg, records = run_staged_search(
        config_cls=config_cls,
        hidden=mm_config.hidden,
        fixed_token_count=bench_config.volume == "uniform",
        evaluate_batch=_evaluate_batch,
        max_shared_bytes=max_shared_bytes,
        is_w8a16=is_w8,
    )
    if rank == 0:
        best_med = records[0]["median_us"]
        print(
            f"[MegaMoE autotune] Winner: {format_kernel_label(best_cfg)} (median={best_med:.2f} us)",
            flush=True,
        )
    return compiled_map[best_cfg], records


autotune_w4a8_kernel = autotune_megamoe_kernel


def save_moe_profile_entry(
    profile_path: str | Path,
    *,
    mm_config: Any,
    kernel_config: Any,
    device_name: str,
    routing: str,
    expert_placement: str,
) -> Path:
    """Create or merge an exact-match W4A8/W8A16 entry into a v1 ``megamoe_profiles.json`` file."""
    from mscclpp.megamoe.profiles import PROFILE_KIND, PROFILE_VERSION, _gpu_key, _validate_profile

    dest = Path(profile_path)
    gpu_key = _gpu_key(device_name)
    today = date.today().isoformat()
    match = {
        "world_size": mm_config.world_size,
        "max_tokens": mm_config.max_tokens,
        "hidden": mm_config.hidden,
        "intermediate": mm_config.intermediate,
        "local_experts": mm_config.local_experts,
        "top_k": mm_config.top_k,
        "gate_up_clamp": "negative" if mm_config.gate_up_clamp < 0 else "nonnegative",
        "weight_dtype": mm_config.weight_dtype,
    }
    entry = {"match": match, "config": asdict(kernel_config)}

    if dest.exists():
        with dest.open(encoding="utf-8") as src:
            data = json.load(src)
        _validate_profile(data)
        if mm_config.is_w8a16:
            data["kind"] = PROFILE_KIND
    else:
        data = {
            "_license": "Copyright (c) Microsoft Corporation. Licensed under the MIT License.",
            "version": PROFILE_VERSION,
            "kind": PROFILE_KIND,
        }

    section = data.get(gpu_key)
    if section is None:
        section = {
            "entries": [entry],
            "provenance": {
                "created_at": today,
                "measured_at": today,
                "hardware": f"NVIDIA {gpu_key} EP{mm_config.world_size} H{mm_config.hidden}/I{mm_config.intermediate}",
                "source": "mscclpp_benchmark.moe_bench --backend megamoe --autotune",
                "scope": (
                    f"unclamped {mm_config.weight_dtype} EP{mm_config.world_size} "
                    f"E{mm_config.num_experts}/top-{mm_config.top_k} "
                    f"routing={routing} placement={expert_placement} sm_margin={mm_config.sm_margin}"
                ),
            },
        }
        data[gpu_key] = section
    else:
        entries = [
            e
            for e in section["entries"]
            if {**e["match"], "weight_dtype": e["match"].get("weight_dtype", "mxfp4")} != match
        ]
        entries.append(entry)
        section["entries"] = entries
        section["provenance"]["measured_at"] = today

    # Older v1 readers reject unknown fields anywhere in the file, including retained entries.
    for gpu in _validate_profile(data).keys() - {"version", "kind"}:
        for row in data[gpu]["entries"]:
            if row["config"].get("hybrid") is False:
                del row["config"]["hybrid"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
    tmp.replace(dest)
    return dest
