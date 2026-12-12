# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Single-process distributed runner launched directly via torchrun, mpirun, or srun."""

from __future__ import annotations

from datetime import timedelta
import os
import platform
import re
from typing import Any

import numpy as np

from .backends import MoELayerBackend, create_layer_backend
from .config import MoEBenchConfig, build_parser, config_from_args
from .reference import CHECK_ATOL, CHECK_RTOL, ROUNDING_SLACK, compare_outputs, make_input
from .results import extract_kernel_profile, format_summary, summarize_kernel_profile, summarize_run, write_json
from .routing import generate_routing, load_summary, send_counts, traffic_summary

_ENV_SCHEMES = (
    ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"),
    ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_SIZE"),
    ("SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID", "SLURM_NTASKS_PER_NODE"),
    ("PMI_RANK", "PMI_SIZE", "PMI_LOCAL_RANK", "PMI_LOCAL_SIZE"),
)


def _parse_slurm_tasks_per_node(spec: str) -> int:
    """Parse homogeneous ``SLURM_TASKS_PER_NODE`` (e.g. ``'8(x2)'`` or ``'4,4'``)."""
    counts = set()
    for part in spec.split(","):
        m = re.fullmatch(r"\s*(\d+)(?:\(x\d+\))?\s*", part)
        if not m:
            raise RuntimeError(f"Cannot parse SLURM_TASKS_PER_NODE={spec!r}")
        counts.add(int(m.group(1)))
    if len(counts) != 1:
        raise RuntimeError(f"Heterogeneous SLURM_TASKS_PER_NODE={spec!r} is not supported")
    return next(iter(counts))


def detect_distributed_env() -> tuple[int, int, int, int]:
    """Detect ``(rank, world_size, local_rank, local_world_size)`` across standard launchers."""
    for rk, wk, lrk, lwk in _ENV_SCHEMES:
        if rk in os.environ and wk in os.environ:
            r, w = int(os.environ[rk]), int(os.environ[wk])
            lr = int(os.environ.get(lrk, r))
            if lwk in os.environ:
                lw = int(os.environ[lwk])
            elif rk == "SLURM_PROCID":
                if "SLURM_TASKS_PER_NODE" in os.environ:
                    lw = _parse_slurm_tasks_per_node(os.environ["SLURM_TASKS_PER_NODE"])
                elif int(os.environ.get("SLURM_NNODES", "1")) > 1:
                    raise RuntimeError(
                        "SLURM_NTASKS_PER_NODE and SLURM_TASKS_PER_NODE are unset on a multi-node Slurm job; "
                        "pass --ntasks-per-node to srun"
                    )
                else:
                    lw = w
            else:
                lw = w
            return r, w, lr, lw
    return 0, 1, 0, 1


def _verify_output(actual, expected, magnitude, rtol: float, atol: float, label: str, rank: int, dist_ops) -> dict:
    stats, first = compare_outputs(actual, expected, rtol=rtol, atol=atol, magnitude=magnitude)
    ranks = dist_ops.all_gather_object({"rank": rank, **stats, "first_mismatch": first})
    total = sum(r["total_elements"] for r in ranks)
    mismatched = sum(r["mismatched_elements"] for r in ranks)
    non_finite = sum(r["non_finite_elements"] for r in ranks)
    fracs = [r["max_tolerance_fraction"] for r in ranks]
    summary = {
        "max_tolerance_fraction": None if any(v is None for v in fracs) else max(fracs),
        "max_abs_error": max(r["max_abs_error"] for r in ranks),
        "mean_abs_error": sum(r["mean_abs_error"] * r["total_elements"] for r in ranks) / max(1, total),
        "mismatched_elements": mismatched,
        "non_finite_elements": non_finite,
        "total_elements": total,
    }
    if mismatched or non_finite:
        bad = next(r for r in ranks if r["first_mismatch"] is not None or r["non_finite_elements"])
        raise RuntimeError(
            f"Correctness check ({label}) failed: {mismatched}/{total} mismatched ({non_finite} non-finite), "
            f"max_abs_error={summary['max_abs_error']:.4g}, rank {bad['rank']}: {bad['first_mismatch']}"
        )
    return summary


class _TorchDistOps:
    def __init__(self, world_size: int) -> None:
        self.world_size = world_size

    def barrier(self) -> None:
        if self.world_size > 1:
            import torch.distributed as dist

            dist.barrier()

    def all_gather_object(self, obj: Any) -> list[Any]:
        if self.world_size == 1:
            return [obj]
        import torch.distributed as dist

        out = [None] * self.world_size
        dist.all_gather_object(out, obj)
        return out


_L2_FLUSH_BYTES = 256 * 1024 * 1024


class _TorchEventFactory:
    def __init__(self, stream: Any, *, device: Any = None, flush_l2: bool = False) -> None:
        self.stream = stream
        self._device = device
        self._l2_buf: Any = None
        if flush_l2:
            import torch

            self._l2_buf = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device=device or "cuda")

    def make_event(self) -> Any:
        import torch

        ev = torch.cuda.Event(enable_timing=True)
        ev.record(self.stream)
        return ev

    def flush_l2(self) -> None:
        if self._l2_buf is None:
            import torch

            self._l2_buf = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device=self._device or "cuda")
        self._l2_buf.zero_()

    def synchronize(self) -> None:
        self.stream.synchronize()


def execute_timed_loop(
    backend: MoELayerBackend,
    inputs: Any,
    topk_ids: Any,
    topk_weights: Any,
    config: MoEBenchConfig,
    *,
    event_factory: Any,
    dist_ops: Any,
    has_layer_graph: bool,
    flush_l2_fn: Any = None,
) -> tuple[list[float], list[dict[str, float]] | None, Any]:
    """Run warmup and pipelined GPU timed loop with ZERO per-iteration barriers or syncs."""
    iters, batch = config.iterations, config.effective_graph_batch if has_layer_graph else 1
    record_phases = backend.supports_phases() and not has_layer_graph
    comm_only = config.backend == "unfused" and config.compute == "none"
    ev_count = (3 if comm_only else 4) if record_phases else 2
    event_sets = [[event_factory.make_event() for _ in range(ev_count)] for _ in range(iters)]
    event_factory.synchronize()

    last_out = None
    for _ in range(config.warmup):
        last_out = backend.replay_graph() if has_layer_graph else backend.run_layer(inputs, topk_ids, topk_weights)
    event_factory.synchronize()
    dist_ops.barrier()

    if has_layer_graph and config.graph_timing == "steady-state":
        backend.replay_graph()

    flush_l2 = None
    if config.flush_l2:
        flush_l2 = flush_l2_fn if flush_l2_fn is not None else getattr(event_factory, "flush_l2", None)

    # Pipelined timed loop: no dist.barrier() and no stream.synchronize() per iteration.
    stream = event_factory.stream
    for ev in event_sets:
        if flush_l2 is not None:
            flush_l2()
        if has_layer_graph:
            ev[0].record(stream)
            last_out = backend.replay_graph()
            ev[1].record(stream)
        elif record_phases:
            last_out = backend.run_layer(inputs, topk_ids, topk_weights, events=ev)
        else:
            ev[0].record(stream)
            last_out = backend.run_layer(inputs, topk_ids, topk_weights)
            ev[1].record(stream)
    event_factory.synchronize()

    totals_us: list[float] = []
    phases_us: list[dict[str, float]] | None = [] if record_phases else None
    for ev in event_sets:
        if record_phases:
            if comm_only:
                t = ev[0].elapsed_time(ev[2]) * 1000.0
                totals_us.append(t)
                phases_us.append(
                    {
                        "dispatch_us": ev[0].elapsed_time(ev[1]) * 1000.0,
                        "combine_us": ev[1].elapsed_time(ev[2]) * 1000.0,
                        "total_us": t,
                    }
                )
            else:
                t = ev[0].elapsed_time(ev[3]) * 1000.0
                totals_us.append(t)
                phases_us.append(
                    {
                        "dispatch_us": ev[0].elapsed_time(ev[1]) * 1000.0,
                        "compute_us": ev[1].elapsed_time(ev[2]) * 1000.0,
                        "combine_us": ev[2].elapsed_time(ev[3]) * 1000.0,
                        "total_us": t,
                    }
                )
        else:
            totals_us.append(ev[0].elapsed_time(ev[1]) * 1000.0 / batch)
    return totals_us, phases_us, last_out


def _torch_kernel_profiler(
    step_fn: Any,
    num_iters: int,
    *,
    flush_l2: bool,
    dist_ops: Any,
    device: Any,
    flush_l2_fn: Any = None,
) -> list[Any]:
    """Run a separate bounded Kineto CUDA profiling pass after the timed loop."""
    import torch
    import torch.profiler as tp

    do_flush = flush_l2_fn
    if flush_l2 and do_flush is None:
        l2_buf = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device=device or "cuda")
        do_flush = l2_buf.zero_
    step_fn()
    torch.cuda.synchronize(device)
    dist_ops.barrier()
    schedule = tp.schedule(wait=0, warmup=1, active=1, repeat=1)
    with tp.profile(activities=[tp.ProfilerActivity.CUDA], schedule=schedule, acc_events=True) as prof:
        for _ in range(2):
            for _ in range(num_iters):
                if flush_l2 and do_flush is not None:
                    do_flush()
                    torch.cuda.synchronize(device)
                if flush_l2 and dist_ops.world_size > 1:
                    dist_ops.barrier()
                step_fn()
            torch.cuda.synchronize(device)
            prof.step()
    return list(prof.key_averages())


def _resolve_cuda_device(device: Any) -> Any:
    """Normalize string/int/torch.device CUDA targets without importing torch on CPU mocks."""
    if device is None:
        return None
    if getattr(device, "type", None) == "cuda":
        return device
    if (isinstance(device, str) and device.startswith("cuda")) or type(device) is int:
        import torch

        return torch.device("cuda", device) if type(device) is int else torch.device(device)
    return None


def run_benchmark(
    config: MoEBenchConfig,
    *,
    rank: int = 0,
    device: Any = None,
    backend: MoELayerBackend | None = None,
    inputs: Any = None,
    event_factory: Any = None,
    dist_ops: Any = None,
    hardware_info: dict[str, Any] | None = None,
    kernel_profiler: Any = None,
) -> dict:
    """Execute one complete benchmark run: routing, setup, optional checks, timing, reporting."""
    config.validate()
    plan = generate_routing(config, rank)
    dist_ops = dist_ops or _TorchDistOps(config.world_size)

    local_exp = np.bincount(plan.topk_ids[plan.topk_ids >= 0], minlength=config.num_experts).astype(int)
    global_exp = np.sum(np.asarray(dist_ops.all_gather_object(local_exp.tolist()), dtype=np.int64), axis=0).tolist()
    local_counts = global_exp[rank * config.experts_per_rank : (rank + 1) * config.experts_per_rank]
    sends = dist_ops.all_gather_object(send_counts(plan.topk_ids, config.experts_per_rank, config.world_size))
    traffic = traffic_summary([r for r, _ in sends], [t for _, t in sends], config.gpus_per_node)
    expert_load = load_summary(global_exp, config.world_size)

    cuda_device = _resolve_cuda_device(device)
    if cuda_device is not None:
        device = cuda_device

    if inputs is None:
        import torch

        device = device or torch.device("cuda", rank % config.gpus_per_node)
        cuda_device = _resolve_cuda_device(device)
        inputs = make_input(plan.capacity_tokens, config.hidden, config.seed, rank, device)
        topk_ids = torch.from_numpy(plan.padded_ids()).to(device=device, dtype=torch.int64)
        topk_weights = torch.from_numpy(plan.padded_weights()).to(device=device, dtype=torch.float32)
    elif hasattr(inputs, "detach"):
        import torch

        if device is None:
            device = inputs.device
            cuda_device = _resolve_cuda_device(device)
            if cuda_device is not None:
                device = cuda_device
        topk_ids = torch.from_numpy(plan.padded_ids()).to(device=device, dtype=torch.int64)
        topk_weights = torch.from_numpy(plan.padded_weights()).to(device=device, dtype=torch.float32)
    else:
        topk_ids, topk_weights = plan.padded_ids(), plan.padded_weights()

    dev_ctx = None
    if cuda_device is not None:
        import torch

        dev_ctx = torch.cuda.device(cuda_device)
        dev_ctx.__enter__()

    owned = backend is None
    try:
        if event_factory is None:
            import torch

            stream = torch.cuda.current_stream(cuda_device) if cuda_device is not None else torch.cuda.current_stream()
            event_factory = _TorchEventFactory(stream, device=cuda_device or device, flush_l2=config.flush_l2)

        if owned:
            backend = create_layer_backend(config.backend, config, rank, device)
        backend.setup(inputs, topk_ids, topk_weights, active_tokens=plan.active_tokens, local_counts=local_counts)
        has_layer_graph = backend.capture_graph(config.graph, config.effective_graph_batch)

        rtol = CHECK_RTOL if config.rtol is None else config.rtol
        atol = CHECK_ATOL if config.atol is None else config.atol
        checks, expected, magnitude = {}, None, None
        use_verify_hook = bool(getattr(backend, "comm_only", False) and hasattr(backend, "run_verify"))
        if config.check:
            out = (
                backend.run_verify(inputs, topk_ids, topk_weights)
                if use_verify_hook
                else (backend.replay_graph() if has_layer_graph else backend.run_layer(inputs, topk_ids, topk_weights))
            )
            event_factory.synchronize()
            expected, magnitude = backend.reference_output(inputs, topk_ids, topk_weights)
            checks["initial"] = _verify_output(out, expected, magnitude, rtol, atol, "initial", rank, dist_ops)
            orig = inputs.clone() if hasattr(inputs, "clone") else inputs.copy()
            if hasattr(inputs, "mul_"):
                inputs.mul_(0.61).add_(0.17)
            else:
                inputs[:] = inputs * 0.61 + 0.17
            backend.refresh_input(inputs)
            out_c = (
                backend.run_verify(inputs, topk_ids, topk_weights)
                if use_verify_hook
                else (backend.replay_graph() if has_layer_graph else backend.run_layer(inputs, topk_ids, topk_weights))
            )
            event_factory.synchronize()
            exp_c, mag_c = backend.reference_output(inputs, topk_ids, topk_weights)
            checks["changed_input"] = _verify_output(out_c, exp_c, mag_c, rtol, atol, "changed_input", rank, dist_ops)
            inputs.copy_(orig) if hasattr(inputs, "copy_") else inputs.__setitem__(slice(None), orig)
            backend.refresh_input(inputs)
            event_factory.synchronize()

        totals_us, phases_us, last_out = execute_timed_loop(
            backend,
            inputs,
            topk_ids,
            topk_weights,
            config,
            event_factory=event_factory,
            dist_ops=dist_ops,
            has_layer_graph=has_layer_graph,
        )
        correctness = None
        if config.check:
            after_out = backend.run_verify(inputs, topk_ids, topk_weights) if use_verify_hook else last_out
            if use_verify_hook:
                event_factory.synchronize()
            checks["after_timing"] = _verify_output(
                after_out, expected, magnitude, rtol, atol, "after_timing", rank, dist_ops
            )
            fracs = [c["max_tolerance_fraction"] for c in checks.values()]
            correctness = {
                "status": "passed",
                "rtol": rtol,
                "atol": atol,
                "rounding_slack": ROUNDING_SLACK,
                "max_tolerance_fraction": None if any(v is None for v in fracs) else max(fracs),
                "max_abs_error": max(c["max_abs_error"] for c in checks.values()),
                "checks": checks,
            }

        kernel_profile = None
        if config.profile_kernels:
            profile_iters = max(1, min(config.iterations, 20))
            step_fn = (
                backend.replay_graph if has_layer_graph else lambda: backend.run_layer(inputs, topk_ids, topk_weights)
            )
            prof_kwargs: dict[str, Any] = dict(
                flush_l2=config.flush_l2,
                dist_ops=dist_ops,
                device=cuda_device or device,
            )
            if kernel_profiler is None:
                prof_kwargs["flush_l2_fn"] = getattr(event_factory, "flush_l2", None)
                key_averages = _torch_kernel_profiler(step_fn, profile_iters, **prof_kwargs)
            else:
                key_averages = kernel_profiler(step_fn, profile_iters, **prof_kwargs)
            local_kp = extract_kernel_profile(key_averages)
            all_kp = dist_ops.all_gather_object(local_kp)
            kernel_profile = summarize_kernel_profile(
                all_kp, profile_iterations=profile_iters, flush_l2=config.flush_l2
            )

        if config.trace_out and hasattr(backend, "export_trace"):
            backend.export_trace(config.trace_out, has_layer_graph=has_layer_graph, dist_ops=dist_ops)

        reports = dist_ops.all_gather_object({"totals_us": totals_us, "phases_us": phases_us})
        meta = {
            "hostname": platform.node(),
            "python_version": platform.python_version(),
            **(hardware_info or {}),
            **backend.metadata(),
            "timing_methodology": {
                "per_iter_barrier": False,
                "per_iter_synchronize": False,
                "graph_mode": config.graph,
                "graph_batch": config.effective_graph_batch,
                "graph_timing": config.graph_timing if has_layer_graph else None,
                "flush_l2": config.flush_l2,
            },
        }
        summary = summarize_run(
            config_dict=config.to_dict(),
            per_rank_totals_us=[r["totals_us"] for r in reports],
            per_rank_phases_us=[r["phases_us"] for r in reports],
            active_tokens_per_rank=plan.active_tokens_per_rank,
            traffic=traffic,
            expert_load=expert_load,
            metadata=meta,
            correctness=correctness,
            kernel_profile=kernel_profile,
        )
        report_err: str | None = None
        if rank == 0:
            try:
                print(format_summary(summary), flush=True)
                if config.json_output:
                    write_json(config.json_output, summary)
            except Exception as exc:
                report_err = f"{type(exc).__name__}: {exc}"
        # Synchronize rank-0 reporting outcome across all ranks before teardown so
        # collective close() paths (e.g. TcpBootstrap.barrier) cannot deadlock.
        report_errors = [err for err in dist_ops.all_gather_object(report_err) if err is not None]
        if report_errors:
            raise RuntimeError(f"Rank 0 reporting failed: {report_errors[0]}")
        return summary
    finally:
        try:
            if owned and backend is not None:
                backend.close()
        finally:
            if dev_ctx is not None:
                dev_ctx.__exit__(None, None, None)


def resolve_rendezvous(world: int, local_world: int, env: dict[str, str] | None = None) -> tuple[str, str]:
    """Resolve ``(MASTER_ADDR, MASTER_PORT)``; fail fast on multi-node launches without a shared address."""
    source = os.environ if env is None else env
    addr = source.get("MASTER_ADDR")
    if not addr:
        if world > local_world:
            addr = source.get("SLURM_LAUNCH_NODE_IPADDR")
            if not addr:
                raise RuntimeError(
                    f"Multi-node launch (world_size={world} > local_world_size={local_world}) requires "
                    "MASTER_ADDR to be set to a shared rendezvous address reachable by all nodes."
                )
        else:
            addr = "127.0.0.1"
    port = source.get("MASTER_PORT") or "29500"
    return addr, port


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    rank, world, local_rank, local_world = detect_distributed_env()
    config = config_from_args(args, world_size=world, gpus_per_node=local_world)

    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for benchmark execution")
    cuda_ordinal = 0 if torch.cuda.device_count() == 1 else local_rank
    torch.cuda.set_device(cuda_ordinal)
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    master_addr, master_port = resolve_rendezvous(world, local_world)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = master_port
    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(minutes=5))
    device = torch.device("cuda", cuda_ordinal)
    props = torch.cuda.get_device_properties(device)
    hw = {
        "gpu_name": props.name,
        "compute_capability": [props.major, props.minor],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    try:
        run_benchmark(config, rank=rank, device=device, hardware_info=hw)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
