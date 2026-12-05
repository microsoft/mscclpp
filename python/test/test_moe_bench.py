# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""CPU unit tests for the unified MoE benchmark (no GPU, MPI, or torch required)."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from mscclpp_benchmark.moe_bench import (
    CommBackend,
    ComputeBackend,
    MoEBenchConfig,
    MoELayerBackend,
    build_parser,
    config_from_args,
    create_layer_backend,
    list_backends,
    register_backend,
    run_benchmark,
)
from mscclpp_benchmark.moe_bench.backends.base import _REGISTRY
from mscclpp_benchmark.moe_bench.backends.comm_mscclpp import MscclppEPComm
from mscclpp_benchmark.moe_bench.backends.comm_nccl import NcclEPComm
from mscclpp_benchmark.moe_bench.backends.compute_flashinfer import FlashInferCompute, _parse_version
from mscclpp_benchmark.moe_bench.backends.megamoe import MegaMoELayer, is_megamoe_available
from mscclpp_benchmark.moe_bench.backends.unfused import UnfusedMoELayer
from mscclpp_benchmark.moe_bench.config import ROUTING_PRESETS
from mscclpp_benchmark.moe_bench.plot import _aggregate_records, _series_label, load_summaries, render_plots
from mscclpp_benchmark.moe_bench.reference import CHECK_ATOL, CHECK_RTOL, ROUNDING_SLACK, compare_outputs
from mscclpp_benchmark.moe_bench.results import (
    between_run_diagnostics,
    collect_installed_versions,
    stability_diagnostics,
)
from mscclpp_benchmark.moe_bench.routing import generate_routing, load_route_file
from mscclpp_benchmark.moe_bench.runner import (
    detect_distributed_env,
    execute_timed_loop,
    main as runner_main,
    resolve_rendezvous,
)
from mscclpp_benchmark.moe_bench.summarize import summarize_directory
from mscclpp_benchmark.moe_bench.traffic import send_counts, traffic_summary


class _FakeEvent:
    def __init__(self, clock: list[float]) -> None:
        self._clock, self.ts = clock, 0.0

    def record(self, stream=None) -> None:
        self.ts = self._clock[0]

    def elapsed_time(self, other: _FakeEvent) -> float:
        return other.ts - self.ts


class _SpyEventFactory:
    def __init__(self, clock: list[float]) -> None:
        self.clock, self.stream, self.sync_calls = clock, SimpleNamespace(name="fake"), 0

    def make_event(self) -> _FakeEvent:
        return _FakeEvent(self.clock)

    def synchronize(self) -> None:
        self.sync_calls += 1


class _SpyDistOps:
    def __init__(self, world_size: int = 1) -> None:
        self.world_size, self.barrier_calls = world_size, 0

    def barrier(self) -> None:
        self.barrier_calls += 1

    def all_gather_object(self, obj):
        return [obj for _ in range(self.world_size)]


class _SpyArray:
    def __init__(self, data: np.ndarray) -> None:
        self.data, self.zero_calls = data, 0

    def zero_(self):
        self.zero_calls += 1
        self.data.fill(0)
        return self

    def fill(self, value):
        if value == 0:
            self.zero_calls += 1
        self.data.fill(value)

    def reshape(self, *shape):
        return self.data.reshape(*shape)


class _MockRoutedComm(CommBackend):
    def __init__(self, clock: list[float] | None = None, *, combine_mode: str = "rank_local_reduce") -> None:
        self.adapt_layout, self.route_id_base = True, 0
        self.clock, self._combine_mode = clock or [0.0], combine_mode
        self.received_recv_arg = self.received_expert_out_arg = "unset"
        self.closed = False

    def setup(self, config, rank, inputs, topk_ids, topk_weights, recv, expert_output, output) -> None:
        self.received_recv_arg, self.received_expert_out_arg = recv, expert_output
        self.inputs, self.output = inputs, output
        self.route_ids, self.route_weights = topk_ids.copy(), topk_weights.copy()
        self.route_valid_rows = np.ones(inputs.shape[0], dtype=bool)
        self.combine_buffer = _SpyArray(np.full_like(inputs, -999.0))
        self.native_tokens = np.empty_like(inputs)

    def dispatch(self):
        self.clock[0] += 0.015
        np.copyto(self.native_tokens, self.inputs)
        return self.native_tokens, None

    def combine(self) -> None:
        self.clock[0] += 0.012
        np.copyto(self.output, self.combine_buffer.data)

    def metadata(self):
        return {"communication_backend": "mock-mscclpp-ep", "combine_mode": self._combine_mode}

    def close(self) -> None:
        self.closed = True


class _MockRoutedCompute(ComputeBackend):
    def __init__(self, clock: list[float] | None = None) -> None:
        self.clock, self.routed_calls, self.expert_major_calls = clock or [0.0], 0, 0

    def setup(self, config, rank, counts, device, *, max_tokens_per_rank=None) -> None:
        self.counts, self.rows = list(counts), sum(counts)
        self.max_tokens_per_rank = max_tokens_per_rank

    def compute(self, tokens, out):
        self.expert_major_calls += 1
        np.copyto(out, tokens)
        return out

    def compute_routed(self, tokens, routes, weights, out):
        self.routed_calls += 1
        self.clock[0] += 0.030
        if not self.rows:
            return out
        out.fill(0.0)
        topk, cursor = weights.shape[1], 0
        for e, c in enumerate(self.counts):
            for idx in routes[cursor : cursor + c]:
                tok, slot = int(idx) // topk, int(idx) % topk
                out[tok] += tokens[tok] * float(e + 1) * float(weights[tok, slot])
            cursor += c
        return out

    def metadata(self, *, routed: bool = False):
        return {
            "compute_backend": "flashinfer",
            "compute_output_layout": "bf16_native_routed_weighted" if routed else "bf16_expert_major_unweighted",
            "compute_routing": "fc2_fused_finalize_bf16_atomic" if routed else "topk1_unit_weights",
        }


class _MockLayer(MoELayerBackend):
    def __init__(self, config, rank, device, *, clock: list[float], scale: float = 2.0, stale_bug: bool = False):
        super().__init__(config, rank, device)
        self.clock, self.scale, self.stale_bug = clock, scale, stale_bug
        self.run_calls = self.replay_calls = 0
        self.batch_size, self.has_graph, self._snap = 1, False, None

    def setup(self, inputs, topk_ids, topk_weights, *, active_tokens=None, local_counts=None) -> None:
        self.inputs, self.output = inputs, np.empty_like(inputs)

    def _once(self) -> np.ndarray:
        src = self._snap if (self.stale_bug and self._snap is not None) else self.inputs
        return np.multiply(src, self.scale, out=self.output)

    def run_layer(self, inputs, topk_ids, topk_weights, *, events=None):
        self.run_calls += 1
        if events is not None:
            events[0].record()
            self.clock[0] += 0.010
            events[1].record()
            self._once()
            self.clock[0] += 0.025
            events[2].record()
            self.clock[0] += 0.015
            events[3].record()
        else:
            self._once()
            self.clock[0] += 0.050
        return self.output

    def capture_graph(self, mode: str, batch_size: int) -> bool:
        if mode == "none":
            return False
        self.has_graph, self.batch_size, self._snap = mode == "layer", batch_size, self.inputs.copy()
        return self.has_graph

    def replay_graph(self):
        self.replay_calls += 1
        for _ in range(self.batch_size):
            self._once()
            self.clock[0] += 0.040
        return self.output

    def supports_phases(self) -> bool:
        return not self.has_graph

    def reference_output(self, inputs, topk_ids, topk_weights):
        return inputs * self.scale, np.abs(inputs * self.scale)

    def metadata(self):
        return {"layer_backend": "mock-layer"}

    def close(self) -> None:
        pass


def test_registry_and_config_validation(tmp_path, monkeypatch):
    assert {"unfused", "megamoe"} <= set(list_backends())
    monkeypatch.setitem(_REGISTRY, "test-custom-moe", lambda c, r, d: _MockLayer(c, r, d, clock=[0.0]))
    cfg = MoEBenchConfig(backend="test-custom-moe", graph="none")
    assert isinstance(create_layer_backend("test-custom-moe", cfg, 0, None), _MockLayer)
    with pytest.raises(ValueError, match="Unknown MoE backend"):
        create_layer_backend("missing", cfg, 0, None)

    parser = build_parser()
    base = config_from_args(parser.parse_args([]), world_size=8, gpus_per_node=8)
    assert (base.experts_per_rank, base.num_experts, base.top_k, base.combine_mode) == (16, 128, 8, "rank_local_reduce")
    ov = config_from_args(
        parser.parse_args(["--num-experts", "64", "--combine-mode", "direct_send", "--routing", "zipf_skewed"]),
        world_size=8,
        gpus_per_node=8,
    )
    assert (ov.experts_per_rank, ov.combine_mode, ov.routing) == (8, "direct_send", "zipf_skewed")
    assert len(ROUTING_PRESETS) == 11
    for removed in ("even", "weak_uneven", "strong_uneven"):
        assert removed not in ROUTING_PRESETS

    with pytest.raises(ValueError, match="direct_send"):
        MoEBenchConfig(world_size=4, gpus_per_node=4, layout="rank_major", combine_mode="direct_send").validate()
    with pytest.raises(ValueError, match="nccl-ep throughput"):
        MoEBenchConfig(world_size=4, gpus_per_node=4, comm="nccl-ep", comm_mode="throughput", graph="layer").validate()
    with pytest.raises(ValueError, match="megamoe"):
        MoEBenchConfig(backend="megamoe", world_size=4, gpus_per_node=4, graph="mlp").validate()

    yml = tmp_path / "bench.yaml"
    yml.write_text("hidden: 4096\nintermediate: 6656\nrouting: zipf_skewed\n", encoding="utf-8")
    assert (
        config_from_args(
            parser.parse_args(["--config", str(yml), "--tokens", "64"]), world_size=4, gpus_per_node=4
        ).tokens_per_rank
        == 64
    )
    assert _parse_version("0.7.2+cu130") >= (0, 7, 1) and _parse_version("4.8.1.dev0") >= (4, 8, 0)


def test_detect_distributed_env(monkeypatch):
    for k in (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "OMPI_COMM_WORLD_RANK",
        "OMPI_COMM_WORLD_SIZE",
        "SLURM_PROCID",
        "SLURM_NTASKS",
        "PMI_RANK",
        "PMI_SIZE",
    ):
        monkeypatch.delenv(k, raising=False)
    assert detect_distributed_env() == (0, 1, 0, 1)
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert detect_distributed_env() == (3, 8, 3, 4)
    monkeypatch.delenv("RANK")
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "2")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    assert detect_distributed_env()[:2] == (2, 4)


@pytest.mark.parametrize("preset", ROUTING_PRESETS)
def test_routing_presets_and_traffic_matrix(preset):
    cfg = MoEBenchConfig(
        world_size=8, gpus_per_node=4, tokens_per_rank=32, experts_per_rank=4, top_k=4, routing=preset, seed=123
    )
    route_m, tok_m = [], []
    for r in range(8):
        p = generate_routing(cfg, r)
        assert p.topk_ids.shape == (32, 4) and (p.topk_ids >= 0).all() and (p.topk_ids < cfg.num_experts).all()
        assert (np.diff(np.sort(p.topk_ids, axis=1), axis=1) > 0).all() and np.allclose(
            p.topk_weights.sum(axis=1), 1.0, atol=1e-6
        )
        assert np.array_equal(p.topk_ids, generate_routing(cfg, r).topk_ids)
        rc, tc = send_counts(p.topk_ids, cfg.experts_per_rank, 8)
        route_m.append(rc)
        tok_m.append(tc)
    tr = traffic_summary(route_m, tok_m, 4)
    assert sum(sum(row) for row in route_m) == 8 * 32 * 4
    if preset == "idle_half":
        assert tr["idle_receivers"] == 4
    if preset == "hot_last_rank":
        assert tr["busiest_receiver"] == 7
    if preset == "local_heavy":
        assert tr["same_gpu_route_fraction"] > 0.65
    if preset == "remote_heavy":
        assert tr["same_gpu_route_fraction"] < 0.35
    if preset == "intra_node_heavy":
        assert tr["same_node_route_fraction"] > 0.65
    if preset == "cross_node_heavy":
        assert tr["same_node_route_fraction"] < 0.35


def test_ragged_volume_and_padding():
    c0 = MoEBenchConfig(
        world_size=8,
        gpus_per_node=4,
        tokens_per_rank=32,
        experts_per_rank=4,
        top_k=4,
        routing="zipf_skewed",
        volume="ragged",
        frame=0,
        seed=77,
    )
    c1 = MoEBenchConfig(
        world_size=8,
        gpus_per_node=4,
        tokens_per_rank=32,
        experts_per_rank=4,
        top_k=4,
        routing="zipf_skewed",
        volume="ragged",
        frame=1,
        seed=77,
    )
    p0, p1 = generate_routing(c0, 0), generate_routing(c1, 0)
    assert sum(p0.active_tokens_per_rank) == 256 and p0.capacity_tokens == 40
    assert p0.active_tokens_per_rank != p1.active_tokens_per_rank and sorted(p0.active_tokens_per_rank) == sorted(
        p1.active_tokens_per_rank
    )
    for r in range(8):
        pr = generate_routing(c0, r)
        pids, pw = pr.padded_ids(), pr.padded_weights()
        assert (pids[pr.active_tokens :] == -1).all() and (pw[pr.active_tokens :] == 0.0).all()
        assert sum(send_counts(pids, 4, 8)[0]) == pr.active_tokens * 4


def test_compare_outputs_zero_tolerance_and_rounding_slack():
    zeros = np.zeros((4, 8), dtype=np.float32)
    stats, first = compare_outputs(zeros, zeros, rtol=0.0, atol=0.0)
    assert first is None and stats["mismatched_elements"] == 0 and stats["max_tolerance_fraction"] == 0.0
    assert "NaN" not in json.dumps(stats, allow_nan=False)

    bad = zeros.copy()
    bad[1, 2] = 0.25
    s_bad, f_bad = compare_outputs(bad, zeros, rtol=0.0, atol=0.0)
    assert s_bad["mismatched_elements"] == 1 and s_bad["max_tolerance_fraction"] is None and f_bad["index"] == [1, 2]
    json.dumps({"stats": s_bad, "first": f_bad}, allow_nan=False)

    nan_arr = zeros.copy()
    nan_arr[0, 0] = np.nan
    s_nan, f_nan = compare_outputs(nan_arr, zeros, rtol=CHECK_RTOL, atol=CHECK_ATOL)
    assert s_nan["non_finite_elements"] == 1 and s_nan["relative_l2"] is None and f_nan["actual"] is None
    json.dumps({"stats": s_nan, "first": f_nan}, allow_nan=False)

    # Nearly cancelling sum passes with BF16 rounding slack, fails without it.
    act, mag = np.full((2, 4), 0.10, dtype=np.float32), np.full((2, 4), 10.0, dtype=np.float32)
    assert compare_outputs(act, np.zeros((2, 4), dtype=np.float32), 0.05, 0.01)[0]["mismatched_elements"] == 8
    assert (
        compare_outputs(act, np.zeros((2, 4), dtype=np.float32), 0.05, 0.01, magnitude=mag)[0]["mismatched_elements"]
        == 0
    )
    assert ROUNDING_SLACK == 2.0**-6


def test_unfused_routed_fixes_and_idle_receiver():
    cfg = MoEBenchConfig(
        backend="unfused",
        tokens_per_rank=4,
        hidden=128,
        intermediate=128,
        experts_per_rank=2,
        top_k=2,
        layout="rank_major",
        graph="none",
    )
    comm, compute = _MockRoutedComm(), _MockRoutedCompute()
    layer = UnfusedMoELayer(cfg, 0, "cpu", comm=comm, compute=compute)
    x = np.random.default_rng(0).standard_normal((4, 128)).astype(np.float32)
    ids = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.int64)
    w = np.array([[0.3, 0.7], [0.6, 0.4], [0.25, 0.75], [0.8, 0.2]], dtype=np.float32)
    layer.setup(x, ids, w, local_counts=[4, 4])

    # Unused expert-major recv/expert_output NOT allocated; metadata accurate; actual combine_buffer verified!
    assert layer.recv is None and layer.expert_output is None and comm.received_recv_arg is None
    meta = layer.metadata()
    assert not meta["expert_major_buffers_allocated"] and meta["routed_compute_path"]
    assert (
        meta["compute_output_layout"] == "bf16_native_routed_weighted"
        and meta["compute_routing"] == "fc2_fused_finalize_bf16_atomic"
    )

    out = layer.run_layer(x, ids, w)
    expected = sum(x * (ids[:, s : s + 1] + 1).astype(np.float32) * w[:, s : s + 1] for s in range(2))
    assert np.allclose(comm.combine_buffer.data, expected, atol=1e-5) and np.allclose(out, expected, atol=1e-5)
    assert compute.routed_calls >= 2 and compute.expert_major_calls == 0
    layer.close()
    assert comm.closed

    # Idle receiver: zeroed once at setup, NEVER during timed iterations!
    comm_i, comp_i = _MockRoutedComm(), _MockRoutedCompute()
    idle = UnfusedMoELayer(
        MoEBenchConfig(
            backend="unfused",
            tokens_per_rank=4,
            hidden=128,
            intermediate=128,
            experts_per_rank=2,
            top_k=1,
            layout="rank_major",
            graph="none",
        ),
        0,
        "cpu",
        comm=comm_i,
        compute=comp_i,
    )
    idle.setup(
        np.ones((4, 128), dtype=np.float32),
        np.full((4, 1), -1, dtype=np.int64),
        np.zeros((4, 1), dtype=np.float32),
        local_counts=[0, 0],
    )
    assert comm_i.combine_buffer.zero_calls == 1
    for _ in range(5):
        idle.run_layer(
            np.ones((4, 128), dtype=np.float32), np.full((4, 1), -1, dtype=np.int64), np.zeros((4, 1), dtype=np.float32)
        )
    assert comm_i.combine_buffer.zero_calls == 1 and comp_i.routed_calls == 0


def test_megamoe_optional_import_and_mocked_execution():
    cfg = MoEBenchConfig(
        backend="megamoe",
        tokens_per_rank=6,
        hidden=16,
        intermediate=16,
        experts_per_rank=2,
        top_k=2,
        input_mode="direct",
        graph="none",
    )
    with mock.patch("importlib.util.find_spec", return_value=None):
        assert is_megamoe_available() is False
    layer = MegaMoELayer(cfg, 0, "cpu")
    assert layer.supports_phases() is False
    with mock.patch.object(layer, "_import_megamoe", side_effect=RuntimeError("MSCCLPP_BUILD_EXT_MEGAMOE=ON")):
        with pytest.raises(RuntimeError, match="MSCCLPP_BUILD_EXT_MEGAMOE=ON"):
            layer.setup(np.zeros((6, 16), dtype=np.float32), np.zeros((6, 2), dtype=np.int64), np.ones((6, 2)))

    calls, barriers = [], []
    layer.context = lambda x, ids, sc, output=None, stream=None: (
        calls.append(x.shape[0]),
        np.multiply(x, 3.0, out=output),
    )
    layer.bootstrap = SimpleNamespace(barrier=lambda: barriers.append(1))
    layer._active_tokens = 4
    layer.inputs, layer.output = np.zeros((4, 16), dtype=np.float32), np.empty((4, 16), dtype=np.float32)
    layer.ids, layer.scores = np.zeros((4, 2), dtype=np.int32), np.full((4, 2), 0.5, dtype=np.float32)
    # Direct mode stages inputs outside timing (setup / refresh_input); run_layer() must not copy per iteration.
    layer.refresh_input(np.ones((6, 16), dtype=np.float32))
    out = layer.run_layer(np.full((6, 16), 9.0, dtype=np.float32), layer.ids, layer.scores)
    assert calls == [4] and np.all(out == 3.0)  # still sees staged 1.0, not unstaged 9.0
    layer.refresh_input(np.full((6, 16), 2.0, dtype=np.float32))
    out2 = layer.run_layer(np.zeros((6, 16), dtype=np.float32), layer.ids, layer.scores)
    assert calls == [4, 4] and np.all(out2 == 6.0)
    layer.close()
    assert len(barriers) == 1 and layer.context is None


def test_timed_loop_no_per_iter_barriers_graph_batch_and_end_to_end(tmp_path):
    # Eager mode: zero per-iter barriers/syncs, exact phase breakdown.
    clock = [0.0]
    cfg = MoEBenchConfig(
        tokens_per_rank=8,
        hidden=128,
        intermediate=128,
        experts_per_rank=2,
        top_k=2,
        graph="none",
        warmup=3,
        iterations=12,
    )
    b = _MockLayer(cfg, 0, "cpu", clock=clock)
    x, ids, w = (
        np.ones((8, 128), dtype=np.float32),
        np.zeros((8, 2), dtype=np.int64),
        np.full((8, 2), 0.5, dtype=np.float32),
    )
    b.setup(x, ids, w)
    ev, dist = _SpyEventFactory(clock), _SpyDistOps(1)
    totals, phases, _ = execute_timed_loop(b, x, ids, w, cfg, event_factory=ev, dist_ops=dist, has_layer_graph=False)
    assert dist.barrier_calls == 1 and ev.sync_calls == 3 and len(totals) == 12
    assert all(pytest.approx(50.0) == t for t in totals) and all(pytest.approx(25.0) == p["compute_us"] for p in phases)

    # Layer graph with --graph-batch 10 + steady-state priming.
    clock_g = [0.0]
    cfg_g = MoEBenchConfig(
        backend="megamoe",
        tokens_per_rank=8,
        hidden=128,
        intermediate=128,
        experts_per_rank=2,
        top_k=2,
        graph="layer",
        graph_batch=10,
        graph_timing="steady-state",
        warmup=2,
        iterations=6,
    )
    bg = _MockLayer(cfg_g, 0, "cpu", clock=clock_g)
    bg.setup(x, ids, w)
    assert bg.capture_graph("layer", 10) is True
    ev_g, dist_g = _SpyEventFactory(clock_g), _SpyDistOps(1)
    totals_g, phases_g, _ = execute_timed_loop(
        bg, x, ids, w, cfg_g, event_factory=ev_g, dist_ops=dist_g, has_layer_graph=True
    )
    assert bg.replay_calls == 9 and dist_g.barrier_calls == 1 and ev_g.sync_calls == 3 and phases_g is None
    assert all(pytest.approx(40.0) == t for t in totals_g)

    # End-to-end --check (initial + changed_input + after_timing), JSON, stability, plotting.
    paths = []
    for name, graph, fname in (("unfused", "none", "a.json"), ("megamoe", "layer", "b.json")):
        clk = [0.0]
        c = MoEBenchConfig(
            backend=name,
            tokens_per_rank=16,
            hidden=128,
            intermediate=128,
            experts_per_rank=4,
            top_k=2,
            graph=graph,
            graph_batch=5,
            warmup=2,
            iterations=10,
            check=True,
            json_output=str(tmp_path / fname),
        )
        s = run_benchmark(
            c,
            rank=0,
            device="cpu",
            backend=_MockLayer(c, 0, "cpu", clock=clk),
            inputs=np.random.default_rng(7).standard_normal((16, 128)).astype(np.float32),
            event_factory=_SpyEventFactory(clk),
            dist_ops=_SpyDistOps(1),
        )
        assert s["correctness"]["status"] == "passed" and set(s["correctness"]["checks"]) == {
            "initial",
            "changed_input",
            "after_timing",
        }
        assert (
            s["stability"]["split_prefix_pass"] is True and not s["metadata"]["timing_methodology"]["per_iter_barrier"]
        )
        assert json.loads((tmp_path / fname).read_text(encoding="utf-8"))["schema_version"] == 1
        paths.append(tmp_path / fname)

    # Changed-input check must catch stale graph buffers!
    stale_c = MoEBenchConfig(
        backend="megamoe",
        tokens_per_rank=8,
        hidden=128,
        intermediate=128,
        experts_per_rank=2,
        top_k=2,
        graph="layer",
        graph_batch=2,
        warmup=1,
        iterations=4,
        check=True,
    )
    with pytest.raises(RuntimeError, match="changed_input"):
        run_benchmark(
            stale_c,
            rank=0,
            device="cpu",
            backend=_MockLayer(stale_c, 0, "cpu", clock=[0.0], stale_bug=True),
            inputs=x.copy(),
            event_factory=_SpyEventFactory([0.0]),
            dist_ops=_SpyDistOps(1),
        )

    assert stability_diagnostics([100.0] * 10 + [140.0] * 10)["split_prefix_pass"] is False
    figs = render_plots(load_summaries(paths), tmp_path / "figs")
    assert len(figs) == 6 and all(p.exists() and p.stat().st_size > 0 for p in figs)


# ---------------------------------------------------------------------------
# Regression tests for PR #994 Copilot review findings
# ---------------------------------------------------------------------------
def test_comm_mscclpp_close_does_not_mask_partial_setup_failure():
    # Finding 1: if is_available() returns False or initialize() raises before self.x is assigned,
    # close() in finally must not raise AttributeError and mask the real setup failure.
    comm = MscclppEPComm()
    comm.comm = SimpleNamespace(name="partial-comm")
    assert comm.x is None
    with pytest.raises(RuntimeError, match="unavailable"):
        try:
            raise RuntimeError("MSCCL++ latency EP is unavailable")
        finally:
            comm.close()
    assert comm.comm is None and comm.group is None


def test_config_yaml_preserved_when_cli_flags_omitted(tmp_path):
    # Finding 3: omitted CLI flags must NOT overwrite YAML values with CLI defaults.
    yml = tmp_path / "custom.yaml"
    yml.write_text(
        "\n".join(
            [
                "hidden: 4096",
                "intermediate: 6656",
                "experts_per_rank: 4",
                "top_k: 4",
                "tokens_per_rank: 32",
                "routing: zipf_skewed",
                "combine_mode: direct_send",
                "graph: none",
                "check: true",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parser = build_parser()
    cfg = config_from_args(parser.parse_args(["--config", str(yml), "--tokens", "64"]), world_size=4, gpus_per_node=4)
    assert cfg.tokens_per_rank == 64  # explicit CLI override wins
    assert cfg.intermediate == 6656
    assert cfg.experts_per_rank == 4
    assert cfg.top_k == 4
    assert cfg.routing == "zipf_skewed"
    assert cfg.combine_mode == "direct_send"
    assert cfg.graph == "none"
    assert cfg.check is True

    # Explicit --no-check overrides YAML check: true.
    cfg_no_check = config_from_args(
        parser.parse_args(["--config", str(yml), "--no-check"]), world_size=4, gpus_per_node=4
    )
    assert cfg_no_check.check is False


def test_plot_series_keys_distinguish_combine_mode_and_graph(tmp_path):
    # Finding 4: distinct combine_mode or graph modes must not merge into one curve or suppress delta plot.
    def _rec(combine_mode="rank_local_reduce", graph="layer", batch=10, med=50.0):
        cfg = MoEBenchConfig(
            backend="unfused",
            comm="mscclpp-ep",
            comm_mode="latency",
            layout="expert_major",
            combine_mode=combine_mode,
            graph=graph,
            graph_batch=batch,
            tokens_per_rank=32,
        )
        return {
            "config": cfg.to_dict(),
            "latency": {"slowest_rank": {"median_us": med, "p95_us": med * 1.05}},
            "stability": {"split_prefix_pass": True},
        }

    r_local, r_direct = _rec(combine_mode="rank_local_reduce", med=60.0), _rec(combine_mode="direct_send", med=52.0)
    assert _series_label(r_local) != _series_label(r_direct)
    figs_cm = render_plots([r_local, r_direct], tmp_path / "figs_cm")
    assert any(p.name == "delta_pct.png" for p in figs_cm)

    r_eager, r_graph = _rec(graph="none", med=75.0), _rec(graph="layer", batch=10, med=55.0)
    assert _series_label(r_eager) != _series_label(r_graph)
    figs_gr = render_plots([r_eager, r_graph], tmp_path / "figs_gr")
    assert any(p.name == "delta_pct.png" for p in figs_gr)


def test_rendezvous_multinode_requires_master_addr_and_single_rank_inits_pg(monkeypatch):
    # Finding 5: multi-node launch without MASTER_ADDR / SLURM_LAUNCH_NODE_IPADDR fails fast.
    with pytest.raises(RuntimeError, match="MASTER_ADDR"):
        resolve_rendezvous(world=16, local_world=8, env={})
    assert resolve_rendezvous(world=16, local_world=8, env={"SLURM_LAUNCH_NODE_IPADDR": "198.51.100.10"}) == (
        "198.51.100.10",
        "29500",
    )
    assert resolve_rendezvous(
        world=16, local_world=8, env={"MASTER_ADDR": "198.51.100.20", "MASTER_PORT": "29600"}
    ) == ("198.51.100.20", "29600")
    assert resolve_rendezvous(world=1, local_world=1, env={}) == ("127.0.0.1", "29500")

    # Finding 6: single-rank main() initializes and tears down the default process group.
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(k, raising=False)
    pg_events: list[tuple] = []
    initialized = [False]

    fake_dist = SimpleNamespace(
        is_initialized=lambda: initialized[0],
        init_process_group=lambda backend, rank, world_size, timeout: (
            pg_events.append(("init", backend, rank, world_size)),
            initialized.__setitem__(0, True),
        ),
        destroy_process_group=lambda: (
            pg_events.append(("destroy",)),
            initialized.__setitem__(0, False),
        ),
    )
    fake_torch = SimpleNamespace(
        __version__="2.9.0",
        version=SimpleNamespace(cuda="13.0"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            set_device=lambda idx: None,
            set_stream=lambda s: None,
            Stream=lambda: SimpleNamespace(),
            get_device_properties=lambda dev: SimpleNamespace(name="FakeGPU", major=10, minor=0),
        ),
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_bf16_reduced_precision_reduction=True))
        ),
        device=lambda kind, idx: f"{kind}:{idx}",
        distributed=fake_dist,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    with mock.patch("mscclpp_benchmark.moe_bench.runner.run_benchmark", return_value={}) as mocked_run:
        runner_main(["--graph", "none"])
    assert mocked_run.called
    assert pg_events == [("init", "gloo", 0, 1), ("destroy",)]


# ---------------------------------------------------------------------------
# Regression tests for dev-guide & repo-docs critique items (#1, #2, #4, #6, #7, #10)
# ---------------------------------------------------------------------------
def test_megamoe_aot_default_skips_jit_and_staged_refresh_is_noop(monkeypatch):
    # Item #1: without --w4-profile, MegaMoELayer passes kernel=None (builtin AOT, no compile_kernel call).
    compile_calls: list = []
    passed_kernels: list = []

    class _FakeTensor:
        def __init__(self, shape, dtype="f32", device="cpu"):
            self.shape, self.dtype, self.device = shape, dtype, device
            self.copy_calls = 0

        def copy_(self, other):
            self.copy_calls += 1
            return self

        def to(self, *a, **kw):
            return self

        def contiguous(self):
            return self

        def __getitem__(self, item):
            return _FakeTensor(self.shape, self.dtype, self.device)

        def __truediv__(self, other):
            return self

    fake_torch = SimpleNamespace(
        float8_e4m3fn="fp8",
        uint8="u8",
        float32="f32",
        int32="i32",
        Generator=lambda device=None: SimpleNamespace(manual_seed=lambda s: None),
        empty=lambda shape, dtype=None, device=None: _FakeTensor(shape, dtype, device),
        empty_like=lambda t: _FakeTensor(t.shape, t.dtype, t.device),
        randn=lambda shape, dtype=None, device=None, generator=None: _FakeTensor(shape, dtype, device),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    def _make_mm_tuple():
        return (
            lambda boot: SimpleNamespace(),  # Communicator
            SimpleNamespace(create=lambda r, w: SimpleNamespace(initialize=lambda addr: None, barrier=lambda: None)),
            lambda mm_cfg, comm, *w, kernel=None: (passed_kernels.append(kernel), SimpleNamespace())[1],
            lambda **kw: SimpleNamespace(
                is_w8a16=(kw["weight_dtype"] == "mxfp8"),
                local_experts=1,
                hidden=kw["hidden"],
                intermediate=kw["intermediate"],
            ),
            lambda src: (src, src),
            lambda src: (src, src),
            lambda kcfg, cache_dir=None: (compile_calls.append(kcfg), "jit-kernel")[1],
            lambda mm_cfg, profile_path=None: {"profile": profile_path},
        )

    # Without --w4-profile -> builtin AOT (kernel=None, compile_kernel NOT invoked)
    cfg_aot = MoEBenchConfig(
        backend="megamoe", tokens_per_rank=4, hidden=128, intermediate=128, experts_per_rank=1, top_k=1, graph="none"
    )
    layer_aot = MegaMoELayer(cfg_aot, 0, "cpu")
    with mock.patch.object(layer_aot, "_import_megamoe", side_effect=_make_mm_tuple):
        layer_aot.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))
    assert compile_calls == [] and passed_kernels == [None]

    # Item #2: in staged mode, refresh_input() is a no-op (no self-aliasing copy_).
    layer_aot.refresh_input(_FakeTensor((4, 128)))
    assert layer_aot.inputs.copy_calls == 0

    # With --w4-profile -> resolves profile and calls compile_kernel
    cfg_jit = MoEBenchConfig(
        backend="megamoe",
        tokens_per_rank=4,
        hidden=128,
        intermediate=128,
        experts_per_rank=1,
        top_k=1,
        graph="none",
        w4_profile="",
    )
    layer_jit = MegaMoELayer(cfg_jit, 0, "cpu")
    with mock.patch.object(layer_jit, "_import_megamoe", side_effect=_make_mm_tuple):
        layer_jit.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))
    assert len(compile_calls) == 1 and passed_kernels[-1] == "jit-kernel"


def test_config_validation_hardening(tmp_path):
    # Item #4: ragged odd capacity_tokens for nccl-ep throughput, unsupported direct_send, megamoe dtypes, unknown YAML keys.
    with pytest.raises(ValueError, match="even capacity_tokens"):
        MoEBenchConfig(
            world_size=4,
            gpus_per_node=4,
            comm="nccl-ep",
            comm_mode="throughput",
            tokens_per_rank=4,
            volume="ragged",
            graph="none",
        ).validate()
    with pytest.raises(ValueError, match="direct_send"):
        MoEBenchConfig(world_size=4, gpus_per_node=4, comm="nccl-ep", combine_mode="direct_send").validate()
    with pytest.raises(ValueError, match="direct_send"):
        MoEBenchConfig(backend="megamoe", world_size=4, gpus_per_node=4, combine_mode="direct_send").validate()
    with pytest.raises(ValueError, match="dtype pair"):
        MoEBenchConfig(backend="megamoe", weight_dtype="mxfp8", activation_dtype="mxfp8").validate()
    with pytest.raises(ValueError, match="activation_scale"):
        MoEBenchConfig(
            backend="megamoe", weight_dtype="mxfp4", activation_dtype="mxfp8", activation_scale=1.0
        ).validate()
    with pytest.raises(ValueError, match="finite positive"):
        MoEBenchConfig(
            backend="megamoe", weight_dtype="mxfp4", activation_dtype="fp8_static", activation_scale=0.0
        ).validate()
    # Valid fp8_static with positive scale passes.
    MoEBenchConfig(
        backend="megamoe", weight_dtype="mxfp4", activation_dtype="fp8_static", activation_scale=0.5
    ).validate()

    bad_yml = tmp_path / "bad.yaml"
    bad_yml.write_text("hidden: 4096\nunknown_typo_key: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown --config YAML keys: unknown_typo_key"):
        config_from_args(build_parser().parse_args(["--config", str(bad_yml)]), world_size=1, gpus_per_node=1)


def test_comm_backend_uses_adapted_layout_and_multinode_metadata(monkeypatch):
    # Item #6: layout adaptation authority lives on each CommBackend.
    mscclpp_comm, nccl_comm = MscclppEPComm(), NcclEPComm()
    assert (
        mscclpp_comm.uses_adapted_layout(MoEBenchConfig(comm="mscclpp-ep", comm_mode="latency", layout="expert_major"))
        is False
    )
    assert (
        mscclpp_comm.uses_adapted_layout(MoEBenchConfig(comm="mscclpp-ep", comm_mode="latency", layout="rank_major"))
        is True
    )
    assert (
        nccl_comm.uses_adapted_layout(MoEBenchConfig(comm="nccl-ep", comm_mode="latency", layout="expert_major"))
        is False
    )
    assert (
        nccl_comm.uses_adapted_layout(
            MoEBenchConfig(comm="nccl-ep", comm_mode="throughput", layout="expert_major", graph="none")
        )
        is True
    )

    # Item #10: MscclppEPComm uses config.gpus_per_node < world (not LOCAL_WORLD_SIZE) for transport metadata.
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    fake_ep = SimpleNamespace(
        MoEMode=SimpleNamespace(LATENCY="L"),
        DispatchLayout=SimpleNamespace(EXPERT_MAJOR="EM"),
        CombineMode=SimpleNamespace(RANK_LOCAL_REDUCE="RLR"),
        MoECommunicatorConfig=lambda **kw: SimpleNamespace(**kw),
        MoECommunicator=lambda cfg: SimpleNamespace(is_available=lambda: True, initialize=lambda: None),
    )
    fake_mscclpp = SimpleNamespace(
        __version__="0.9.0",
        CommGroup=lambda torch_group=None: SimpleNamespace(nranks_per_ipc_domain=8),
        ep=fake_ep,
    )
    fake_dist = SimpleNamespace(distributed_c10d=SimpleNamespace(_get_default_group=lambda: object()))
    fake_torch = SimpleNamespace(distributed=fake_dist, cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "mscclpp", fake_mscclpp)
    monkeypatch.setitem(sys.modules, "mscclpp.ep", fake_ep)

    cfg_mn = MoEBenchConfig(
        world_size=8, gpus_per_node=4, comm="mscclpp-ep", comm_mode="latency", layout="expert_major"
    )
    comm = MscclppEPComm()
    fake_in = SimpleNamespace(shape=(16, 4096), device="cuda:0")
    comm.setup(cfg_mn, 0, fake_in, fake_in, fake_in, fake_in, fake_in, fake_in)
    assert comm.metadata()["communication_transport"] == "cuda_ipc_mnnvl"
    comm.close()


def test_plot_deduplicates_legend_distinguishes_volume_profile_and_aggregates_duplicates(tmp_path):
    # Item #7: volume=ragged & w4_profile in labels, multi-axis legend dedup, explicit median aggregation of duplicates.
    def _mk(routing, tokens, med, *, backend="megamoe", volume="uniform", w4_profile=None, stable=True):
        cfg = MoEBenchConfig(
            backend=backend,
            routing=routing,
            tokens_per_rank=tokens,
            volume=volume,
            w4_profile=w4_profile,
            graph="layer",
            graph_batch=4,
        )
        return {
            "config": cfg.to_dict(),
            "latency": {"slowest_rank": {"median_us": med, "p95_us": med * 1.1}},
            "stability": {"split_prefix_pass": stable},
        }

    r_unif = _mk("balanced", 32, 60.0, volume="uniform")
    r_rag = _mk("balanced", 32, 70.0, volume="ragged")
    r_prof = _mk("zipf", 32, 55.0, volume="uniform", w4_profile="/tmp/custom_prof.json")
    assert _series_label(r_unif) != _series_label(r_rag)
    assert "ragged" in _series_label(r_rag)
    assert "profile=custom_prof.json" in _series_label(r_prof)

    # Duplicate (routing, label, tokens) aggregated via median (not overwritten or zigzagged).
    dup_a, dup_b, dup_c = _mk("balanced", 32, 50.0), _mk("balanced", 32, 70.0), _mk("balanced", 32, 90.0)
    agg = _aggregate_records([dup_a, dup_b, dup_c])
    cells = agg["balanced"][_series_label(dup_a)]
    assert list(cells) == [32]
    assert cells[32]["count"] == 3 and cells[32]["median"]["median_us"] == pytest.approx(70.0)
    assert cells[32]["median"]["min_us"] == pytest.approx(50.0) and cells[32]["median"]["max_us"] == pytest.approx(90.0)

    # Series appearing ONLY in the second routing panel still renders cleanly with multi-axis legend.
    figs = render_plots([r_unif, r_prof], tmp_path / "figs_multi")
    assert len(figs) == 6 and all(p.exists() and p.stat().st_size > 0 for p in figs)


# ---------------------------------------------------------------------------
# Regression tests for 4 remaining PR #994 Copilot review findings
# ---------------------------------------------------------------------------
def test_run_benchmark_converts_routing_tensors_for_torch_cuda_inputs(monkeypatch):
    # Finding 1: passing a torch tensor as inputs= must infer device=inputs.device and convert topk_ids/weights.
    class _FakeTorchTensor:
        def __init__(self, arr: np.ndarray, device: str = "cuda:0", dtype: str = "float32") -> None:
            self.arr, self.device, self.dtype = arr, device, dtype

        def detach(self):
            return self

        def to(self, *, device=None, dtype=None):
            return _FakeTorchTensor(self.arr, device=device or self.device, dtype=dtype or self.dtype)

    fake_torch = SimpleNamespace(
        int64="torch.int64",
        float32="torch.float32",
        from_numpy=lambda arr: _FakeTorchTensor(arr, device="cpu", dtype=str(arr.dtype)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    seen: dict = {}

    class _InspectBackend(_MockLayer):
        def setup(self, inputs, topk_ids, topk_weights, *, active_tokens=None, local_counts=None) -> None:
            seen["device"] = self.device
            seen["ids"] = topk_ids
            seen["weights"] = topk_weights
            self.inputs, self.output = inputs, inputs

        def run_layer(self, inputs, topk_ids, topk_weights, *, events=None):
            self.clock[0] += 0.020
            return self.output

        def supports_phases(self) -> bool:
            return False

    clk = [0.0]
    cfg = MoEBenchConfig(
        backend="test-cuda-inspect",
        tokens_per_rank=4,
        hidden=128,
        intermediate=128,
        experts_per_rank=2,
        top_k=2,
        graph="none",
        warmup=1,
        iterations=2,
    )
    monkeypatch.setitem(_REGISTRY, "test-cuda-inspect", lambda c, r, d: _InspectBackend(c, r, d, clock=clk))
    fake_in = _FakeTorchTensor(np.ones((4, 128), dtype=np.float32), device="cuda:2", dtype="bfloat16")
    run_benchmark(
        cfg,
        rank=0,
        device=None,
        inputs=fake_in,
        event_factory=_SpyEventFactory(clk),
        dist_ops=_SpyDistOps(1),
    )
    assert seen["device"] == "cuda:2"
    assert (
        isinstance(seen["ids"], _FakeTorchTensor)
        and seen["ids"].device == "cuda:2"
        and seen["ids"].dtype == "torch.int64"
    )
    assert (
        isinstance(seen["weights"], _FakeTorchTensor)
        and seen["weights"].device == "cuda:2"
        and seen["weights"].dtype == "torch.float32"
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -1e-4, True])
def test_config_rejects_nonfinite_or_negative_rtol_atol(bad):
    # Finding 2: reject NaN, +/-inf, negative, or bool rtol/atol; preserve 0.0 for exact checks.
    with pytest.raises(ValueError, match="rtol"):
        MoEBenchConfig(rtol=bad).validate()
    with pytest.raises(ValueError, match="atol"):
        MoEBenchConfig(atol=bad).validate()
    MoEBenchConfig(rtol=0.0, atol=0.0).validate()


def test_config_cli_experts_per_rank_supersedes_yaml_num_experts(tmp_path):
    # Finding 3: explicit CLI --experts-per-rank must override YAML num_experts when --num-experts is omitted.
    yml = tmp_path / "experts.yaml"
    yml.write_text("num_experts: 64\n", encoding="utf-8")
    parser = build_parser()

    # Neither CLI flag -> YAML num_experts applies (64 / 4 = 16).
    cfg_yaml = config_from_args(parser.parse_args(["--config", str(yml)]), world_size=4, gpus_per_node=4)
    assert cfg_yaml.experts_per_rank == 16 and cfg_yaml.num_experts == 64

    # Explicit CLI --experts-per-rank -> supersedes YAML num_experts (4 * 4 = 16).
    cfg_epr = config_from_args(
        parser.parse_args(["--config", str(yml), "--experts-per-rank", "4"]), world_size=4, gpus_per_node=4
    )
    assert cfg_epr.experts_per_rank == 4 and cfg_epr.num_experts == 16

    # Explicit CLI --num-experts still takes precedence when supplied.
    cfg_ne = config_from_args(
        parser.parse_args(["--config", str(yml), "--experts-per-rank", "4", "--num-experts", "32"]),
        world_size=4,
        gpus_per_node=4,
    )
    assert cfg_ne.experts_per_rank == 8 and cfg_ne.num_experts == 32


def test_plot_separates_heterogeneous_workloads_in_aggregation(tmp_path):
    # Finding 4: runs with different model shapes / world sizes must not merge into one aggregated point.
    def _rec(hidden, med, *, world=8):
        cfg = MoEBenchConfig(
            backend="megamoe",
            world_size=world,
            gpus_per_node=min(world, 8),
            hidden=hidden,
            intermediate=4608,
            experts_per_rank=4,
            top_k=8,
            tokens_per_rank=32,
            routing="balanced",
            graph="layer",
            graph_batch=4,
        )
        return {
            "config": cfg.to_dict(),
            "latency": {"slowest_rank": {"median_us": med, "p95_us": med * 1.05}},
            "stability": {"split_prefix_pass": True},
        }

    r_4k, r_8k = _rec(4096, 60.0), _rec(8192, 110.0)
    agg = _aggregate_records([r_4k, r_8k])
    series = agg["balanced"]
    assert len(series) == 2
    assert any("H4096" in k for k in series) and any("H8192" in k for k in series)
    figs = render_plots([r_4k, r_8k], tmp_path / "figs_shapes")
    assert any(p.name == "delta_pct.png" for p in figs)


# ---------------------------------------------------------------------------
# Tests for PR #947 + EP32 integration (route-file, provenance, versions,
# summarize, between-run diagnostics, upgraded plots, bootstrap retries)
# ---------------------------------------------------------------------------
def test_route_file_replay_and_validation(tmp_path):
    counts = np.array([5, 3, 4, 4], dtype=np.int32)
    total = int(counts.sum())
    ids = np.array([[i % 8, (i + 3) % 8] for i in range(total)], dtype=np.int32)
    weights = np.full((total, 2), 0.5, dtype=np.float32)
    npz_path = tmp_path / "frame0.npz"
    np.savez_compressed(npz_path, counts=counts, ids=ids, weights=weights)

    cfg = MoEBenchConfig(
        world_size=4, gpus_per_node=4, experts_per_rank=2, top_k=2, tokens_per_rank=4, route_file=str(npz_path)
    )
    p0, p1 = generate_routing(cfg, 0), generate_routing(cfg, 1)
    assert p0.active_tokens == 5 and p1.active_tokens == 3 and p0.capacity_tokens == 5
    assert np.array_equal(p0.topk_ids, ids[:5]) and np.array_equal(p1.topk_ids, ids[5:8])
    assert (p1.padded_ids()[3:] == -1).all() and (p1.padded_weights()[3:] == 0.0).all()

    # Invalid route files fail closed.
    bad_dup = tmp_path / "bad_dup.npz"
    np.savez(bad_dup, counts=counts, ids=np.zeros((total, 2), dtype=np.int32), weights=weights)
    with pytest.raises(ValueError, match="duplicate"):
        load_route_file(bad_dup, cfg, 0)

    bad_sum = tmp_path / "bad_sum.npz"
    np.savez(bad_sum, counts=counts, ids=ids, weights=np.ones((total, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_route_file(bad_sum, cfg, 0)

    bad_missing = tmp_path / "bad_missing.npz"
    np.savez(bad_missing, counts=counts, ids=ids)
    with pytest.raises(ValueError, match="missing required arrays"):
        load_route_file(bad_missing, cfg, 0)

    # Odd capacity_tokens rejected for nccl-ep throughput.
    cfg_nccl = MoEBenchConfig(
        world_size=4,
        gpus_per_node=4,
        comm="nccl-ep",
        comm_mode="throughput",
        graph="none",
        experts_per_rank=2,
        top_k=2,
        tokens_per_rank=4,
        route_file=str(npz_path),
    )
    with pytest.raises(ValueError, match="even route_file capacity_tokens"):
        generate_routing(cfg_nccl, 0)


def test_provenance_versions_and_route_file_in_run_benchmark(tmp_path):
    counts = np.array([6], dtype=np.int32)
    ids = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]], dtype=np.int32)
    weights = np.tile(np.array([[0.4, 0.6]], dtype=np.float32), (6, 1))
    npz_path = tmp_path / "single.npz"
    np.savez(npz_path, counts=counts, ids=ids, weights=weights)

    class _ProvenanceLayer(_MockLayer):
        def weight_sha256(self) -> str:
            return "a" * 64

    cfg = MoEBenchConfig(
        backend="unfused",
        world_size=1,
        gpus_per_node=1,
        tokens_per_rank=6,
        hidden=128,
        intermediate=128,
        experts_per_rank=4,
        top_k=2,
        route_file=str(npz_path),
        graph="none",
        warmup=1,
        iterations=4,
    )
    x = np.random.default_rng(11).standard_normal((6, 128)).astype(np.float32)
    clk1, clk2 = [0.0], [0.0]
    s1 = run_benchmark(
        cfg,
        rank=0,
        device="cpu",
        backend=_ProvenanceLayer(cfg, 0, "cpu", clock=clk1),
        inputs=x.copy(),
        event_factory=_SpyEventFactory(clk1),
        dist_ops=_SpyDistOps(1),
    )
    s2 = run_benchmark(
        cfg,
        rank=0,
        device="cpu",
        backend=_ProvenanceLayer(cfg, 0, "cpu", clock=clk2),
        inputs=x.copy(),
        event_factory=_SpyEventFactory(clk2),
        dist_ops=_SpyDistOps(1),
    )
    p1, p2 = s1["metadata"]["provenance"], s2["metadata"]["provenance"]
    assert len(p1["route_sha256"]) == 64 and p1["route_sha256"] == p2["route_sha256"]
    assert len(p1["input_sha256"]) == 64 and p1["input_sha256"] == p2["input_sha256"]
    assert len(p1["weight_sha256"]) == 64 and p1["weight_sha256"] == p2["weight_sha256"]
    assert p1["route_file"] == str(npz_path)
    assert isinstance(s1["metadata"]["versions"], dict)
    assert isinstance(collect_installed_versions(), dict)


def test_between_run_diagnostics_and_summarize_cli(tmp_path):
    assert between_run_diagnostics([100.0])["between_pair_pass"] is None
    tight = between_run_diagnostics([100.0, 102.0])
    assert tight["between_pair_pass"] is True and tight["spread_pct"] < 5.0
    wide = between_run_diagnostics([100.0, 120.0])
    assert wide["between_pair_pass"] is False and wide["spread_pct"] > 5.0

    def _write_run(name, *, backend, comm="mscclpp-ep", med=100.0, p95=105.0, split_ok=True):
        cfg = MoEBenchConfig(
            backend=backend,
            comm=comm,
            world_size=4,
            gpus_per_node=4,
            tokens_per_rank=32,
            hidden=4096,
            intermediate=4608,
            experts_per_rank=4,
            top_k=8,
            routing="balanced",
            graph="layer",
            graph_batch=4,
        )
        payload = {
            "schema_version": 1,
            "config": cfg.to_dict(),
            "metadata": {"versions": {"torch": "2.11.0"}, "provenance": {"route_sha256": "b" * 64}},
            "latency": {
                "slowest_rank": {"median_us": med, "p95_us": p95, "mean_us": med, "min_us": med, "max_us": p95},
                "throughput_tokens_per_s": 4 * 32 * 1e6 / med,
                "slowest_rank_samples_us": [med] * 10,
                "phases": None,
            },
            "stability": {"split_prefix_pass": split_ok},
            "correctness": {"status": "passed", "max_abs_error": 0.001, "max_tolerance_fraction": 0.1},
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
        (tmp_path / f"{name}.status").write_text("0\n", encoding="utf-8")

    # Repeated baseline runs + faster megamoe + partial failure (.status=1, no .json)
    _write_run("moe-balanced-mscclpp-a", backend="unfused", comm="mscclpp-ep", med=100.0, p95=105.0)
    _write_run("moe-balanced-mscclpp-b", backend="unfused", comm="mscclpp-ep", med=102.0, p95=107.0)
    _write_run("moe-balanced-megamoe", backend="megamoe", med=50.5, p95=52.0)
    (tmp_path / "moe-balanced-nccl").with_suffix(".status").write_text("1\n", encoding="utf-8")
    (tmp_path / "versions.json").write_text(json.dumps({"mscclpp": "0.9.0"}), encoding="utf-8")

    out = summarize_directory(tmp_path, versions_file=tmp_path / "versions.json")
    assert (tmp_path / "results.json").exists() and (tmp_path / "results.csv").exists()
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "failed (exit 1)" in md and "2.00x" in md and "pair:PASS" in md and "mscclpp" in md
    assert len(out["between_run"]) == 1 and out["versions"]["torch"] == "2.11.0"


def test_plot_whiskers_gaps_sm_margin_and_deterministic_svg(tmp_path):
    def _mk(routing, tokens, med, *, sm_margin=32, stable=True):
        cfg = MoEBenchConfig(
            backend="megamoe",
            world_size=8,
            gpus_per_node=4,
            routing=routing,
            tokens_per_rank=tokens,
            sm_margin=sm_margin,
            graph="layer",
            graph_batch=4,
        )
        return {
            "config": cfg.to_dict(),
            "latency": {"slowest_rank": {"median_us": med, "p95_us": med * 1.08}},
            "stability": {"split_prefix_pass": stable},
        }

    # Varying sm_margin separates series; repeated runs create whiskers; missing budget leaves a gap.
    records = [
        _mk("balanced", 16, 60.0, sm_margin=32),
        _mk("balanced", 16, 62.0, sm_margin=32),
        _mk("balanced", 64, 120.0, sm_margin=32),  # T=32 intentionally missing
        _mk("balanced", 16, 55.0, sm_margin=16),
        _mk("balanced", 32, 80.0, sm_margin=16),
        _mk("balanced", 64, 110.0, sm_margin=16),
    ]
    agg = _aggregate_records(records)
    labels = sorted(agg["balanced"])
    assert len(labels) == 2 and any("sm=32" in s for s in labels) and any("sm=16" in s for s in labels)
    figs = render_plots(records, tmp_path / "figs_upgraded")
    names = {p.name for p in figs}
    assert names == {
        "latency_median.png",
        "latency_median.svg",
        "latency_p95.png",
        "latency_p95.svg",
        "delta_pct.png",
        "delta_pct.svg",
    }
    svg_text = (tmp_path / "figs_upgraded" / "delta_pct.svg").read_text(encoding="utf-8")
    assert "<dc:date>" not in svg_text


def test_megamoe_bootstrap_retries(monkeypatch):
    with pytest.raises(ValueError, match="bootstrap_retries"):
        MoEBenchConfig(backend="megamoe", bootstrap_retries=0).validate()

    class _FakeTensor:
        def __init__(self, shape, dtype="f32", device="cpu"):
            self.shape, self.dtype, self.device = shape, dtype, device

        def copy_(self, other):
            return self

        def to(self, *a, **kw):
            return self

        def contiguous(self):
            return self

        def __getitem__(self, item):
            return _FakeTensor(self.shape, self.dtype, self.device)

        def __truediv__(self, other):
            return self

    fake_torch = SimpleNamespace(
        float8_e4m3fn="fp8",
        uint8="u8",
        float32="f32",
        int32="i32",
        Generator=lambda device=None: SimpleNamespace(manual_seed=lambda s: None),
        empty=lambda shape, dtype=None, device=None: _FakeTensor(shape, dtype, device),
        empty_like=lambda t: _FakeTensor(t.shape, t.dtype, t.device),
        randn=lambda shape, dtype=None, device=None, generator=None: _FakeTensor(shape, dtype, device),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("mscclpp_benchmark.moe_bench.backends.megamoe.time.sleep", lambda _: None)

    attempts = [0]

    def _init_flaky(addr):
        attempts[0] += 1
        if attempts[0] < 3:
            raise RuntimeError("transient socket reset")

    mm_tuple = (
        lambda boot: SimpleNamespace(),
        SimpleNamespace(create=lambda r, w: SimpleNamespace(initialize=_init_flaky, barrier=lambda: None)),
        lambda mm_cfg, comm, *w, kernel=None: SimpleNamespace(),
        lambda **kw: SimpleNamespace(
            is_w8a16=False, local_experts=1, hidden=kw["hidden"], intermediate=kw["intermediate"]
        ),
        lambda src: (src, src),
        lambda src: (src, src),
        lambda kcfg, cache_dir=None: None,
        lambda mm_cfg, profile_path=None: None,
    )
    cfg = MoEBenchConfig(
        backend="megamoe",
        tokens_per_rank=4,
        hidden=128,
        intermediate=128,
        experts_per_rank=1,
        top_k=1,
        graph="none",
        bootstrap_retries=3,
    )
    layer = MegaMoELayer(cfg, 0, "cpu")
    with mock.patch.object(layer, "_import_megamoe", return_value=mm_tuple):
        layer.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))
    assert attempts[0] == 3

    # Fails after exhausting retries.
    attempts_fail = [0]

    def _init_always_fail(addr):
        attempts_fail[0] += 1
        raise RuntimeError("unreachable")

    mm_fail = (
        mm_tuple[0],
        SimpleNamespace(create=lambda r, w: SimpleNamespace(initialize=_init_always_fail)),
        *mm_tuple[2:],
    )
    layer2 = MegaMoELayer(MoEBenchConfig(**{**cfg.__dict__, "bootstrap_retries": 2}), 0, "cpu")
    with mock.patch.object(layer2, "_import_megamoe", return_value=mm_fail):
        with pytest.raises(RuntimeError, match="unreachable"):
            layer2.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))
    assert attempts_fail[0] == 2


def test_plot_delta_preserves_series_formula_with_custom_title_and_none_stability_is_descriptive(tmp_path):
    # Finding 1 (plot.py:219): custom --title preserves ({c_lbl} - {b_lbl}) / {b_lbl} (%) formula.
    # Finding 3 (plot.py:74): split_prefix_pass=None (<4 iters) renders as descriptive (stable=False).
    def _rec(backend, med, *, split_pass):
        cfg = MoEBenchConfig(backend=backend, tokens_per_rank=32, routing="balanced", graph="layer", graph_batch=4)
        return {
            "config": cfg.to_dict(),
            "latency": {"slowest_rank": {"median_us": med, "p95_us": med * 1.05}},
            "stability": {"split_prefix_pass": split_pass},
        }

    r_base = _rec("unfused", 100.0, split_pass=None)
    r_cand = _rec("megamoe", 60.0, split_pass=True)
    agg = _aggregate_records([r_base, r_cand])
    b_lbl, c_lbl = sorted(agg["balanced"])
    assert agg["balanced"][_series_label(r_base)][32]["stable"] is False
    assert agg["balanced"][_series_label(r_cand)][32]["stable"] is True

    figs = render_plots([r_base, r_cand], tmp_path / "figs_title", title="GB200 Custom Title")
    delta_svg = (tmp_path / "figs_title" / "delta_pct.svg").read_text(encoding="utf-8")
    assert "GB200 Custom Title" in delta_svg
    assert b_lbl in delta_svg and c_lbl in delta_svg
    assert any(p.name == "delta_pct.png" for p in figs)


def test_flashinfer_setup_uses_actual_route_file_capacity_stride(monkeypatch):
    # Finding 2 (compute_flashinfer.py:97): expert-major indices use actual max_tokens_per_rank
    # (from inputs.shape[0]) rather than reconstructing capacity from config.tokens_per_rank.
    recorded_indices: list[list[int]] = []

    class _FakeTensor:
        def __init__(self, shape, data=None):
            self.shape, self.data = shape, data

        def copy_(self, other):
            return self

        def reshape_as(self, other):
            return self

        def numel(self):
            out = 1
            for d in self.shape:
                out *= d
            return out

        def flatten(self):
            return self

        def __getitem__(self, item):
            return self

        def __ge__(self, other):
            return self

        @property
        def T(self):
            return self

    def _fake_tensor(vals, dtype=None, device=None):
        if dtype == "int64":
            recorded_indices.append(list(vals))
        return _FakeTensor((len(vals),), vals)

    fake_torch = SimpleNamespace(
        int64="int64",
        int32="int32",
        uint8="uint8",
        bfloat16="bf16",
        float8_e4m3fn="fp8",
        float32="f32",
        finfo=lambda dt: SimpleNamespace(max=3.4e38),
        tensor=_fake_tensor,
        empty=lambda shape, dtype=None, device=None: _FakeTensor(shape),
        empty_like=lambda t: _FakeTensor(t.shape),
        ones=lambda shape, device=None: _FakeTensor(shape if isinstance(shape, tuple) else (shape,)),
        full_like=lambda t, v: _FakeTensor(t.shape),
        nonzero=lambda t: _FakeTensor((0,)),
    )
    fake_fi = SimpleNamespace(
        fused_moe=SimpleNamespace(
            ActivationType=SimpleNamespace(Swiglu=SimpleNamespace(value=1)),
            cute_dsl=SimpleNamespace(
                blockscaled_contiguous_gather_grouped_gemm_act_fusion=SimpleNamespace(
                    blockscaled_contiguous_gather_grouped_gemm_act_fusion=lambda *a, **kw: None
                ),
                blockscaled_contiguous_grouped_gemm_finalize_fusion=SimpleNamespace(
                    blockscaled_contiguous_grouped_gemm_finalize_fusion=lambda *a, **kw: None
                ),
            ),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", fake_fi.fused_moe)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.cute_dsl", fake_fi.fused_moe.cute_dsl)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion",
        fake_fi.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion,
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion",
        fake_fi.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion,
    )
    monkeypatch.setattr(
        "mscclpp_benchmark.moe_bench.backends.compute_flashinfer.preflight_flashinfer", lambda c, d: {"fi": "0.7.1"}
    )
    monkeypatch.setattr(
        "mscclpp_benchmark.moe_bench.backends.compute_flashinfer.make_expert_weights",
        lambda h, i, e, s, d: (_FakeTensor((h, i)), _FakeTensor((h, i)), _FakeTensor((i, h))),
    )
    monkeypatch.setattr(
        "mscclpp_benchmark.moe_bench.backends.compute_flashinfer.pack_swiglu_fc1", lambda g, u: _FakeTensor((256, 128))
    )
    monkeypatch.setattr(
        "mscclpp_benchmark.moe_bench.backends.compute_flashinfer.quantize_weights",
        lambda m: (_FakeTensor(m.shape), _FakeTensor(m.shape)),
    )

    # Config has tokens_per_rank=4 (uniform capacity=4), but route-file supplies max_tokens_per_rank=10.
    cfg = MoEBenchConfig(
        world_size=2, gpus_per_node=2, tokens_per_rank=4, hidden=128, intermediate=128, experts_per_rank=2, top_k=1
    )
    comp = FlashInferCompute()
    comp.setup(cfg, rank=0, counts=[2, 3], device="cpu", max_tokens_per_rank=10)
    # Stride per expert must be world_size * 10 = 20 (NOT world_size * 4 = 8)!
    assert recorded_indices == [[0, 1, 20, 21, 22]]
