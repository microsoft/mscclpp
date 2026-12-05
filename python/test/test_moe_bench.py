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
    MoEBenchConfig,
    MoELayerBackend,
    build_parser,
    config_from_args,
    create_layer_backend,
    list_backends,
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
from mscclpp_benchmark.moe_bench.routing import generate_routing, load_route_file, send_counts, traffic_summary
from mscclpp_benchmark.moe_bench.runner import (
    detect_distributed_env,
    execute_timed_loop,
    main as runner_main,
    resolve_rendezvous,
)
from mscclpp_benchmark.moe_bench.summarize import summarize_directory


# ---------------------------------------------------------------------------
# Shared test doubles and compact config/record helpers
# ---------------------------------------------------------------------------
def _cfg(**kw) -> MoEBenchConfig:
    defaults = dict(tokens_per_rank=4, hidden=128, intermediate=128, experts_per_rank=2, top_k=2, graph="none")
    return MoEBenchConfig(**{**defaults, **kw})


def _make_record(med: float, *, p95: float | None = None, split_pass: bool | None = True, **kw) -> dict:
    cfg = MoEBenchConfig(**{**dict(tokens_per_rank=32, routing="balanced", graph="layer", graph_batch=4), **kw})
    p95_val = med * 1.05 if p95 is None else p95
    return {
        "schema_version": 1,
        "config": cfg.to_dict(),
        "metadata": {"versions": {"torch": "2.11.0"}, "provenance": {"route_sha256": "b" * 64}},
        "latency": {
            "slowest_rank": {"median_us": med, "p95_us": p95_val, "mean_us": med, "min_us": med, "max_us": p95_val},
            "throughput_tokens_per_s": cfg.world_size * cfg.tokens_per_rank * 1e6 / med,
            "slowest_rank_samples_us": [med] * 10,
            "phases": None,
        },
        "stability": {"split_prefix_pass": split_pass},
        "correctness": {"status": "passed", "max_abs_error": 0.001, "max_tolerance_fraction": 0.1},
    }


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


class _FakeTensor:
    def __init__(self, shape, *, dtype: str = "f32", device: str = "cpu", arr: np.ndarray | None = None):
        self.shape, self.dtype, self.device, self.arr, self.copy_calls = shape, dtype, device, arr, 0

    def detach(self):
        return self

    def copy_(self, other):
        self.copy_calls += 1
        return self

    def to(self, *args, device=None, dtype=None, **kwargs):
        return _FakeTensor(self.shape, dtype=dtype or self.dtype, device=device or self.device, arr=self.arr)

    def contiguous(self):
        return self

    def reshape_as(self, other):
        return self

    def flatten(self):
        return self

    def numel(self) -> int:
        out = 1
        for d in self.shape:
            out *= d
        return out

    def __getitem__(self, item):
        return _FakeTensor(self.shape, dtype=self.dtype, device=self.device, arr=self.arr)

    def __truediv__(self, other):
        return self

    def __ge__(self, other):
        return self

    @property
    def T(self):
        return self


def _make_fake_torch(recorded_i64: list[list[int]] | None = None) -> SimpleNamespace:
    def _tensor(vals, dtype=None, device=None):
        if recorded_i64 is not None and dtype == "torch.int64":
            recorded_i64.append(list(vals))
        return _FakeTensor((len(vals),), dtype=str(dtype), device=str(device))

    return SimpleNamespace(
        __version__="2.9.0",
        version=SimpleNamespace(cuda="13.0"),
        int64="torch.int64",
        int32="torch.int32",
        uint8="torch.uint8",
        bfloat16="torch.bfloat16",
        float8_e4m3fn="torch.float8_e4m3fn",
        float32="torch.float32",
        finfo=lambda dt: SimpleNamespace(max=3.4e38),
        Generator=lambda device=None: SimpleNamespace(manual_seed=lambda s: None),
        tensor=_tensor,
        from_numpy=lambda arr: _FakeTensor(arr.shape, dtype=str(arr.dtype), device="cpu", arr=arr),
        empty=lambda shape, dtype=None, device=None: _FakeTensor(shape, dtype=str(dtype), device=str(device)),
        empty_like=lambda t: _FakeTensor(t.shape, dtype=t.dtype, device=t.device),
        randn=lambda shape, dtype=None, device=None, generator=None: _FakeTensor(
            shape, dtype=str(dtype), device=str(device)
        ),
        ones=lambda shape, device=None: _FakeTensor(shape if isinstance(shape, tuple) else (shape,)),
        full_like=lambda t, v: _FakeTensor(t.shape, dtype=t.dtype, device=t.device),
        nonzero=lambda t: _FakeTensor((0,)),
    )


class _MockRoutedComm:
    def __init__(self, clock: list[float] | None = None) -> None:
        self.adapt_layout, self.route_id_base, self.clock = True, 0, clock or [0.0]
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
        return {"communication_backend": "mock-mscclpp-ep", "combine_mode": "rank_local_reduce"}

    def close(self) -> None:
        self.closed = True


class _MockRoutedCompute:
    def __init__(self, clock: list[float] | None = None) -> None:
        self.clock, self.routed_calls, self.expert_major_calls = clock or [0.0], 0, 0

    def setup(self, config, rank, counts, device, *, max_tokens_per_rank=None) -> None:
        self.counts, self.rows, self.max_tokens_per_rank = list(counts), sum(counts), max_tokens_per_rank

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
    def __init__(
        self,
        config,
        rank,
        device,
        *,
        clock: list[float],
        scale: float = 2.0,
        stale_bug: bool = False,
        weight_digest: str | None = None,
    ):
        super().__init__(config, rank, device)
        self.clock, self.scale, self.stale_bug, self._w_digest = clock, scale, stale_bug, weight_digest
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

    def weight_sha256(self) -> str | None:
        return self._w_digest

    def reference_output(self, inputs, topk_ids, topk_weights):
        return inputs * self.scale, np.abs(inputs * self.scale)

    def metadata(self):
        return {"layer_backend": "mock-layer"}

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 1. Registry, Config Validation, YAML Precedence, and Env Detection
# ---------------------------------------------------------------------------
def test_registry_defaults_and_yaml_precedence(tmp_path, monkeypatch):
    assert {"unfused", "megamoe"} <= set(list_backends())
    monkeypatch.setitem(_REGISTRY, "test-custom-moe", lambda c, r, d: _MockLayer(c, r, d, clock=[0.0]))
    cfg = _cfg(backend="test-custom-moe")
    assert isinstance(create_layer_backend("test-custom-moe", cfg, 0, None), _MockLayer)
    with pytest.raises(ValueError, match="Unknown MoE backend"):
        create_layer_backend("missing", cfg, 0, None)

    assert len(ROUTING_PRESETS) == 11 and not ({"even", "weak_uneven", "strong_uneven"} & set(ROUTING_PRESETS))
    assert _parse_version("0.7.2+cu130") >= (0, 7, 1) and _parse_version("4.8.1.dev0") >= (4, 8, 0)

    parser = build_parser()
    base = config_from_args(parser.parse_args([]), world_size=8, gpus_per_node=8)
    assert (base.experts_per_rank, base.num_experts, base.top_k, base.combine_mode) == (16, 128, 8, "rank_local_reduce")
    ov = config_from_args(
        parser.parse_args(["--num-experts", "64", "--combine-mode", "direct_send", "--routing", "zipf_skewed"]),
        world_size=8,
        gpus_per_node=8,
    )
    assert (ov.experts_per_rank, ov.combine_mode, ov.routing) == (8, "direct_send", "zipf_skewed")

    yml = tmp_path / "custom.yaml"
    yml.write_text(
        "hidden: 4096\nintermediate: 6656\nnum_experts: 64\ntop_k: 4\ntokens_per_rank: 32\n"
        "routing: zipf_skewed\ncombine_mode: direct_send\ngraph: none\ncheck: true\n",
        encoding="utf-8",
    )
    c_yaml = config_from_args(
        parser.parse_args(["--config", str(yml), "--tokens", "64"]), world_size=4, gpus_per_node=4
    )
    assert (c_yaml.tokens_per_rank, c_yaml.intermediate, c_yaml.experts_per_rank, c_yaml.top_k) == (64, 6656, 16, 4)
    assert (c_yaml.routing, c_yaml.combine_mode, c_yaml.graph, c_yaml.check) == (
        "zipf_skewed",
        "direct_send",
        "none",
        True,
    )
    assert (
        config_from_args(parser.parse_args(["--config", str(yml), "--no-check"]), world_size=4, gpus_per_node=4).check
        is False
    )
    assert (
        config_from_args(
            parser.parse_args(["--config", str(yml), "--experts-per-rank", "4"]), world_size=4, gpus_per_node=4
        ).num_experts
        == 16
    )
    assert (
        config_from_args(
            parser.parse_args(["--config", str(yml), "--experts-per-rank", "4", "--num-experts", "32"]),
            world_size=4,
            gpus_per_node=4,
        ).num_experts
        == 32
    )

    bad_yml = tmp_path / "bad.yaml"
    bad_yml.write_text("hidden: 4096\nunknown_typo_key: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown --config YAML keys: unknown_typo_key"):
        config_from_args(parser.parse_args(["--config", str(bad_yml)]), world_size=1, gpus_per_node=1)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"world_size": 4, "gpus_per_node": 4, "layout": "rank_major", "combine_mode": "direct_send"}, "direct_send"),
        ({"world_size": 4, "gpus_per_node": 4, "comm": "nccl-ep", "combine_mode": "direct_send"}, "direct_send"),
        ({"backend": "megamoe", "world_size": 4, "gpus_per_node": 4, "combine_mode": "direct_send"}, "direct_send"),
        (
            {"world_size": 4, "gpus_per_node": 4, "comm": "nccl-ep", "comm_mode": "throughput", "graph": "layer"},
            "nccl-ep throughput",
        ),
        (
            {
                "world_size": 4,
                "gpus_per_node": 4,
                "comm": "nccl-ep",
                "comm_mode": "throughput",
                "tokens_per_rank": 4,
                "volume": "ragged",
                "graph": "none",
            },
            "even capacity_tokens",
        ),
        ({"backend": "megamoe", "world_size": 4, "gpus_per_node": 4, "graph": "mlp"}, "megamoe"),
        ({"backend": "megamoe", "weight_dtype": "mxfp8", "activation_dtype": "mxfp8"}, "dtype pair"),
        (
            {"backend": "megamoe", "weight_dtype": "mxfp4", "activation_dtype": "mxfp8", "activation_scale": 1.0},
            "activation_scale",
        ),
        (
            {"backend": "megamoe", "weight_dtype": "mxfp4", "activation_dtype": "fp8_static", "activation_scale": 0.0},
            "finite positive",
        ),
        ({"backend": "megamoe", "bootstrap_retries": 0}, "bootstrap_retries"),
        ({"rtol": float("nan")}, "rtol"),
        ({"rtol": float("inf")}, "rtol"),
        ({"rtol": -1e-4}, "rtol"),
        ({"rtol": True}, "rtol"),
        ({"atol": float("-inf")}, "atol"),
        ({"atol": -1e-4}, "atol"),
        ({"atol": True}, "atol"),
    ],
)
def test_config_validation_rejects_invalid_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MoEBenchConfig(**kwargs).validate()
    MoEBenchConfig(rtol=0.0, atol=0.0).validate()
    MoEBenchConfig(
        backend="megamoe", weight_dtype="mxfp4", activation_dtype="fp8_static", activation_scale=0.5
    ).validate()


def test_env_detection_rendezvous_and_single_rank_pg(monkeypatch):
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
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        monkeypatch.delenv(k, raising=False)
    assert detect_distributed_env() == (0, 1, 0, 1)
    for k, v in (("RANK", "3"), ("WORLD_SIZE", "8"), ("LOCAL_RANK", "3"), ("LOCAL_WORLD_SIZE", "4")):
        monkeypatch.setenv(k, v)
    assert detect_distributed_env() == (3, 8, 3, 4)
    monkeypatch.delenv("RANK")
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "2")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    assert detect_distributed_env()[:2] == (2, 4)

    with pytest.raises(RuntimeError, match="MASTER_ADDR"):
        resolve_rendezvous(world=16, local_world=8, env={})
    assert resolve_rendezvous(16, 8, {"SLURM_LAUNCH_NODE_IPADDR": "198.51.100.10"}) == ("198.51.100.10", "29500")
    assert resolve_rendezvous(16, 8, {"MASTER_ADDR": "198.51.100.20", "MASTER_PORT": "29600"}) == (
        "198.51.100.20",
        "29600",
    )
    assert resolve_rendezvous(1, 1, {}) == ("127.0.0.1", "29500")

    monkeypatch.delenv("OMPI_COMM_WORLD_RANK")
    monkeypatch.delenv("OMPI_COMM_WORLD_SIZE")
    pg_events, initialized = [], [False]
    fake_dist = SimpleNamespace(
        is_initialized=lambda: initialized[0],
        init_process_group=lambda b, rank, world_size, timeout: (
            pg_events.append(("init", b, rank, world_size)),
            initialized.__setitem__(0, True),
        ),
        destroy_process_group=lambda: (pg_events.append(("destroy",)), initialized.__setitem__(0, False)),
    )
    ft = _make_fake_torch()
    ft.cuda = SimpleNamespace(
        is_available=lambda: True,
        set_device=lambda i: None,
        set_stream=lambda s: None,
        Stream=lambda: SimpleNamespace(),
        get_device_properties=lambda d: SimpleNamespace(name="FakeGPU", major=10, minor=0),
    )
    ft.backends = SimpleNamespace(
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_bf16_reduced_precision_reduction=True))
    )
    ft.device, ft.distributed = lambda k, i: f"{k}:{i}", fake_dist
    monkeypatch.setitem(sys.modules, "torch", ft)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    with mock.patch("mscclpp_benchmark.moe_bench.runner.run_benchmark", return_value={}) as mocked_run:
        runner_main(["--graph", "none"])
    assert mocked_run.called and pg_events == [("init", "gloo", 0, 1), ("destroy",)]


# ---------------------------------------------------------------------------
# 2. Routing Presets, Traffic Matrix, Ragged Volume, and --route-file
# ---------------------------------------------------------------------------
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
    checks = {
        "idle_half": tr["idle_receivers"] == 4,
        "hot_last_rank": tr["busiest_receiver"] == 7,
        "local_heavy": tr["same_gpu_route_fraction"] > 0.65,
        "remote_heavy": tr["same_gpu_route_fraction"] < 0.35,
        "intra_node_heavy": tr["same_node_route_fraction"] > 0.65,
        "cross_node_heavy": tr["same_node_route_fraction"] < 0.35,
    }
    if preset in checks:
        assert checks[preset]


def test_ragged_volume_and_route_file_replay(tmp_path):
    base = dict(
        world_size=8,
        gpus_per_node=4,
        tokens_per_rank=32,
        experts_per_rank=4,
        top_k=4,
        routing="zipf_skewed",
        volume="ragged",
        seed=77,
    )
    p0, p1 = generate_routing(MoEBenchConfig(**base, frame=0), 0), generate_routing(MoEBenchConfig(**base, frame=1), 0)
    assert sum(p0.active_tokens_per_rank) == 256 and p0.capacity_tokens == 40
    assert p0.active_tokens_per_rank != p1.active_tokens_per_rank and sorted(p0.active_tokens_per_rank) == sorted(
        p1.active_tokens_per_rank
    )
    for r in range(8):
        pr = generate_routing(MoEBenchConfig(**base, frame=0), r)
        pids, pw = pr.padded_ids(), pr.padded_weights()
        assert (pids[pr.active_tokens :] == -1).all() and (pw[pr.active_tokens :] == 0.0).all()
        assert sum(send_counts(pids, 4, 8)[0]) == pr.active_tokens * 4

    counts = np.array([5, 3, 4, 4], dtype=np.int32)
    ids = np.array([[i % 8, (i + 3) % 8] for i in range(16)], dtype=np.int32)
    weights = np.full((16, 2), 0.5, dtype=np.float32)
    npz_path = tmp_path / "frame0.npz"
    np.savez_compressed(npz_path, counts=counts, ids=ids, weights=weights)
    cfg = _cfg(world_size=4, gpus_per_node=4, route_file=str(npz_path))
    rf0, rf1 = generate_routing(cfg, 0), generate_routing(cfg, 1)
    assert (rf0.active_tokens, rf1.active_tokens, rf0.capacity_tokens) == (5, 3, 5)
    assert np.array_equal(rf0.topk_ids, ids[:5]) and np.array_equal(rf1.topk_ids, ids[5:8])
    assert (rf1.padded_ids()[3:] == -1).all() and (rf1.padded_weights()[3:] == 0.0).all()

    for name, payload, match in (
        ("dup.npz", {"counts": counts, "ids": np.zeros((16, 2), dtype=np.int32), "weights": weights}, "duplicate"),
        ("sum.npz", {"counts": counts, "ids": ids, "weights": np.ones((16, 2), dtype=np.float32)}, "sum to 1.0"),
        ("miss.npz", {"counts": counts, "ids": ids}, "missing required arrays"),
    ):
        np.savez(tmp_path / name, **payload)
        with pytest.raises(ValueError, match=match):
            load_route_file(tmp_path / name, cfg, 0)

    with pytest.raises(ValueError, match="even route_file capacity_tokens"):
        generate_routing(
            _cfg(world_size=4, gpus_per_node=4, comm="nccl-ep", comm_mode="throughput", route_file=str(npz_path)), 0
        )


# ---------------------------------------------------------------------------
# 3. Reference Checker
# ---------------------------------------------------------------------------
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

    act, mag = np.full((2, 4), 0.10, dtype=np.float32), np.full((2, 4), 10.0, dtype=np.float32)
    assert compare_outputs(act, np.zeros((2, 4), dtype=np.float32), 0.05, 0.01)[0]["mismatched_elements"] == 8
    assert (
        compare_outputs(act, np.zeros((2, 4), dtype=np.float32), 0.05, 0.01, magnitude=mag)[0]["mismatched_elements"]
        == 0
    )
    assert ROUNDING_SLACK == 2.0**-6


# ---------------------------------------------------------------------------
# 4. Unfused, Comm, FlashInfer, and MegaMoE Backends
# ---------------------------------------------------------------------------
def test_unfused_routed_idle_receiver_comm_and_flashinfer_stride(monkeypatch):
    comm, compute = _MockRoutedComm(), _MockRoutedCompute()
    layer = UnfusedMoELayer(_cfg(layout="rank_major"), 0, "cpu", comm=comm, compute=compute)
    x = np.random.default_rng(0).standard_normal((4, 128)).astype(np.float32)
    ids = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.int64)
    w = np.array([[0.3, 0.7], [0.6, 0.4], [0.25, 0.75], [0.8, 0.2]], dtype=np.float32)
    layer.setup(x, ids, w, local_counts=[4, 4])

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

    comm_i, comp_i = _MockRoutedComm(), _MockRoutedCompute()
    idle = UnfusedMoELayer(_cfg(layout="rank_major", top_k=1), 0, "cpu", comm=comm_i, compute=comp_i)
    idle_x, idle_ids, idle_w = (
        np.ones((4, 128), dtype=np.float32),
        np.full((4, 1), -1, dtype=np.int64),
        np.zeros((4, 1), dtype=np.float32),
    )
    idle.setup(idle_x, idle_ids, idle_w, local_counts=[0, 0])
    for _ in range(5):
        idle.run_layer(idle_x, idle_ids, idle_w)
    assert comm_i.combine_buffer.zero_calls == 1 and comp_i.routed_calls == 0

    mc, nc = MscclppEPComm(), NcclEPComm()
    assert not mc.uses_adapted_layout(_cfg(layout="expert_major")) and mc.uses_adapted_layout(_cfg(layout="rank_major"))
    assert not nc.uses_adapted_layout(_cfg(comm="nccl-ep", layout="expert_major")) and nc.uses_adapted_layout(
        _cfg(comm="nccl-ep", comm_mode="throughput", layout="expert_major")
    )

    mc.comm = SimpleNamespace(name="partial-comm")
    with pytest.raises(RuntimeError, match="unavailable"):
        try:
            raise RuntimeError("MSCCL++ latency EP is unavailable")
        finally:
            mc.close()
    assert mc.comm is None and mc.group is None

    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    fake_ep = SimpleNamespace(
        MoEMode=SimpleNamespace(LATENCY="L"),
        DispatchLayout=SimpleNamespace(EXPERT_MAJOR="EM"),
        CombineMode=SimpleNamespace(RANK_LOCAL_REDUCE="RLR"),
        MoECommunicatorConfig=lambda **kw: SimpleNamespace(**kw),
        MoECommunicator=lambda c: SimpleNamespace(is_available=lambda: True, initialize=lambda: None),
    )
    fake_mscclpp = SimpleNamespace(
        __version__="0.9.0", CommGroup=lambda torch_group=None: SimpleNamespace(nranks_per_ipc_domain=8), ep=fake_ep
    )
    fake_dist = SimpleNamespace(distributed_c10d=SimpleNamespace(_get_default_group=lambda: object()))
    recorded_i64: list[list[int]] = []
    ft = _make_fake_torch(recorded_i64)
    ft.distributed, ft.cuda = fake_dist, SimpleNamespace(is_available=lambda: False)
    for name, mod in (
        ("torch", ft),
        ("torch.distributed", fake_dist),
        ("mscclpp", fake_mscclpp),
        ("mscclpp.ep", fake_ep),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    mc_mn, fake_in = MscclppEPComm(), _FakeTensor((16, 4096), device="cuda:0")
    mc_mn.setup(
        _cfg(world_size=8, gpus_per_node=4, layout="expert_major"),
        0,
        fake_in,
        fake_in,
        fake_in,
        fake_in,
        fake_in,
        fake_in,
    )
    assert mc_mn.metadata()["communication_transport"] == "cuda_ipc_mnnvl"
    mc_mn.close()

    g1 = SimpleNamespace(blockscaled_contiguous_gather_grouped_gemm_act_fusion=lambda *a, **kw: None)
    g2 = SimpleNamespace(blockscaled_contiguous_grouped_gemm_finalize_fusion=lambda *a, **kw: None)
    cute = SimpleNamespace(
        blockscaled_contiguous_gather_grouped_gemm_act_fusion=g1, blockscaled_contiguous_grouped_gemm_finalize_fusion=g2
    )
    fm = SimpleNamespace(ActivationType=SimpleNamespace(Swiglu=SimpleNamespace(value=1)), cute_dsl=cute)
    for name, mod in (
        ("flashinfer", SimpleNamespace(fused_moe=fm)),
        ("flashinfer.fused_moe", fm),
        ("flashinfer.fused_moe.cute_dsl", cute),
        ("flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion", g1),
        ("flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion", g2),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    fi_mod = "mscclpp_benchmark.moe_bench.backends.compute_flashinfer"
    monkeypatch.setattr(f"{fi_mod}.preflight_flashinfer", lambda c, d: {"fi": "0.7.1"})
    monkeypatch.setattr(
        f"{fi_mod}.make_expert_weights",
        lambda h, i, e, s, d: (_FakeTensor((h, i)), _FakeTensor((h, i)), _FakeTensor((i, h))),
    )
    monkeypatch.setattr(f"{fi_mod}.pack_swiglu_fc1", lambda g, u: _FakeTensor((256, 128)))
    monkeypatch.setattr(f"{fi_mod}.quantize_weights", lambda m: (_FakeTensor(m.shape), _FakeTensor(m.shape)))

    FlashInferCompute().setup(_cfg(world_size=2, gpus_per_node=2, top_k=1), 0, [2, 3], "cpu", max_tokens_per_rank=10)
    assert recorded_i64 == [[0, 1, 20, 21, 22]]


def test_megamoe_optional_import_direct_mode_aot_and_bootstrap_retries(monkeypatch):
    with mock.patch("importlib.util.find_spec", return_value=None):
        assert is_megamoe_available() is False
    layer = MegaMoELayer(
        _cfg(backend="megamoe", tokens_per_rank=6, hidden=16, intermediate=16, input_mode="direct"), 0, "cpu"
    )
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
    layer.refresh_input(np.ones((6, 16), dtype=np.float32))
    assert np.all(layer.run_layer(np.full((6, 16), 9.0, dtype=np.float32), layer.ids, layer.scores) == 3.0)
    layer.refresh_input(np.full((6, 16), 2.0, dtype=np.float32))
    assert np.all(layer.run_layer(np.zeros((6, 16), dtype=np.float32), layer.ids, layer.scores) == 6.0)
    assert calls == [4, 4]
    layer.close()
    assert len(barriers) == 1 and layer.context is None

    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch())
    monkeypatch.setattr("mscclpp_benchmark.moe_bench.backends.megamoe.time.sleep", lambda _: None)
    compile_calls, passed_kernels, attempts = [], [], [0]

    def _mm(init_fn):
        return (
            lambda boot: SimpleNamespace(),
            SimpleNamespace(create=lambda r, w: SimpleNamespace(initialize=init_fn, barrier=lambda: None)),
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

    def _flaky(addr):
        attempts[0] += 1
        if attempts[0] < 3:
            raise RuntimeError("transient socket reset")

    cfg_aot = _cfg(backend="megamoe", experts_per_rank=1, top_k=1, bootstrap_retries=3)
    l_aot = MegaMoELayer(cfg_aot, 0, "cpu")
    with mock.patch.object(l_aot, "_import_megamoe", return_value=_mm(_flaky)):
        l_aot.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))
    assert attempts[0] == 3 and compile_calls == [] and passed_kernels == [None]
    l_aot.refresh_input(_FakeTensor((4, 128)))
    assert l_aot.inputs.copy_calls == 0

    l_jit = MegaMoELayer(_cfg(backend="megamoe", experts_per_rank=1, top_k=1, w4_profile=""), 0, "cpu")
    with mock.patch.object(l_jit, "_import_megamoe", return_value=_mm(lambda a: None)):
        l_jit.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))
    assert len(compile_calls) == 1 and passed_kernels[-1] == "jit-kernel"

    fail_n = [0]
    l_fail = MegaMoELayer(_cfg(backend="megamoe", experts_per_rank=1, top_k=1, bootstrap_retries=2), 0, "cpu")
    with mock.patch.object(
        l_fail,
        "_import_megamoe",
        return_value=_mm(
            lambda a: (fail_n.__setitem__(0, fail_n[0] + 1), (_ for _ in ()).throw(RuntimeError("unreachable")))
        ),
    ):
        with pytest.raises(RuntimeError, match="unreachable"):
            l_fail.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))
    assert fail_n[0] == 2


# ---------------------------------------------------------------------------
# 5. Timed Loop, Provenance, Versions, CUDA-Tensor Inputs, and End-to-End Runner
# ---------------------------------------------------------------------------
def test_timed_loop_runner_provenance_and_torch_cuda_inputs(tmp_path, monkeypatch):
    x, ids, w = (
        np.ones((8, 128), dtype=np.float32),
        np.zeros((8, 2), dtype=np.int64),
        np.full((8, 2), 0.5, dtype=np.float32),
    )

    clk = [0.0]
    cfg = _cfg(tokens_per_rank=8, warmup=3, iterations=12)
    b = _MockLayer(cfg, 0, "cpu", clock=clk)
    b.setup(x, ids, w)
    ev, dist = _SpyEventFactory(clk), _SpyDistOps(1)
    totals, phases, _ = execute_timed_loop(b, x, ids, w, cfg, event_factory=ev, dist_ops=dist, has_layer_graph=False)
    assert dist.barrier_calls == 1 and ev.sync_calls == 3 and len(totals) == 12
    assert all(pytest.approx(50.0) == t for t in totals) and all(pytest.approx(25.0) == p["compute_us"] for p in phases)

    clk_g = [0.0]
    cfg_g = _cfg(
        backend="megamoe",
        tokens_per_rank=8,
        graph="layer",
        graph_batch=10,
        graph_timing="steady-state",
        warmup=2,
        iterations=6,
    )
    bg = _MockLayer(cfg_g, 0, "cpu", clock=clk_g)
    bg.setup(x, ids, w)
    assert bg.capture_graph("layer", 10) is True
    ev_g, dist_g = _SpyEventFactory(clk_g), _SpyDistOps(1)
    totals_g, phases_g, _ = execute_timed_loop(
        bg, x, ids, w, cfg_g, event_factory=ev_g, dist_ops=dist_g, has_layer_graph=True
    )
    assert bg.replay_calls == 9 and dist_g.barrier_calls == 1 and ev_g.sync_calls == 3 and phases_g is None
    assert all(pytest.approx(40.0) == t for t in totals_g)

    npz = tmp_path / "single.npz"
    np.savez(
        npz,
        counts=np.array([6], dtype=np.int32),
        ids=np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]], dtype=np.int32),
        weights=np.tile(np.array([[0.4, 0.6]], dtype=np.float32), (6, 1)),
    )
    c_chk = _cfg(
        tokens_per_rank=6,
        experts_per_rank=4,
        route_file=str(npz),
        warmup=2,
        iterations=10,
        check=True,
        json_output=str(tmp_path / "out.json"),
    )
    x6 = np.random.default_rng(11).standard_normal((6, 128)).astype(np.float32)
    clk1, clk2 = [0.0], [0.0]
    s1 = run_benchmark(
        c_chk,
        rank=0,
        device="cpu",
        backend=_MockLayer(c_chk, 0, "cpu", clock=clk1, weight_digest="a" * 64),
        inputs=x6.copy(),
        event_factory=_SpyEventFactory(clk1),
        dist_ops=_SpyDistOps(1),
    )
    s2 = run_benchmark(
        c_chk,
        rank=0,
        device="cpu",
        backend=_MockLayer(c_chk, 0, "cpu", clock=clk2, weight_digest="a" * 64),
        inputs=x6.copy(),
        event_factory=_SpyEventFactory(clk2),
        dist_ops=_SpyDistOps(1),
    )
    assert s1["correctness"]["status"] == "passed" and set(s1["correctness"]["checks"]) == {
        "initial",
        "changed_input",
        "after_timing",
    }
    assert s1["stability"]["split_prefix_pass"] is True and not s1["metadata"]["timing_methodology"]["per_iter_barrier"]
    assert (
        s1["metadata"]["provenance"] == s2["metadata"]["provenance"]
        and len(s1["metadata"]["provenance"]["route_sha256"]) == 64
    )
    assert (
        s1["metadata"]["provenance"]["route_file"] == str(npz)
        and isinstance(s1["metadata"]["versions"], dict)
        and isinstance(collect_installed_versions(), dict)
    )
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["schema_version"] == 1

    stale_c = _cfg(
        backend="megamoe", tokens_per_rank=8, graph="layer", graph_batch=2, warmup=1, iterations=4, check=True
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

    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch())
    seen: dict = {}

    class _InspectBackend(_MockLayer):
        def setup(self, inputs, topk_ids, topk_weights, *, active_tokens=None, local_counts=None) -> None:
            seen.update(device=self.device, ids=topk_ids, weights=topk_weights)
            self.inputs = self.output = inputs

        def run_layer(self, inputs, topk_ids, topk_weights, *, events=None):
            self.clock[0] += 0.020
            return self.output

        def supports_phases(self) -> bool:
            return False

    clk_cu = [0.0]
    monkeypatch.setitem(_REGISTRY, "test-cu", lambda c, r, d: _InspectBackend(c, r, d, clock=clk_cu))
    run_benchmark(
        _cfg(backend="test-cu", warmup=1, iterations=2),
        rank=0,
        device=None,
        inputs=_FakeTensor((4, 128), dtype="bfloat16", device="cuda:2", arr=np.ones((4, 128), dtype=np.float32)),
        event_factory=_SpyEventFactory(clk_cu),
        dist_ops=_SpyDistOps(1),
    )
    assert seen["device"] == "cuda:2" and seen["ids"].device == "cuda:2" and seen["ids"].dtype == "torch.int64"
    assert seen["weights"].device == "cuda:2" and seen["weights"].dtype == "torch.float32"


# ---------------------------------------------------------------------------
# 6. Stability Diagnostics, Summarize CLI, and Upgraded Plotting
# ---------------------------------------------------------------------------
def test_stability_between_run_and_summarize_cli(tmp_path):
    assert stability_diagnostics([100.0] * 10 + [140.0] * 10)["split_prefix_pass"] is False
    assert between_run_diagnostics([100.0])["between_pair_pass"] is None
    assert between_run_diagnostics([100.0, 102.0])["between_pair_pass"] is True
    assert between_run_diagnostics([100.0, 120.0])["between_pair_pass"] is False

    shared = dict(world_size=4, gpus_per_node=4, experts_per_rank=4)
    for name, rec in (
        ("moe-balanced-mscclpp-a", _make_record(100.0, p95=105.0, backend="unfused", comm="mscclpp-ep", **shared)),
        ("moe-balanced-mscclpp-b", _make_record(102.0, p95=107.0, backend="unfused", comm="mscclpp-ep", **shared)),
        ("moe-balanced-megamoe", _make_record(50.5, p95=52.0, backend="megamoe", **shared)),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(rec), encoding="utf-8")
        (tmp_path / f"{name}.status").write_text("0\n", encoding="utf-8")
    (tmp_path / "moe-balanced-nccl.status").write_text("1\n", encoding="utf-8")
    (tmp_path / "versions.json").write_text(json.dumps({"mscclpp": "0.9.0"}), encoding="utf-8")

    out = summarize_directory(tmp_path, versions_file=tmp_path / "versions.json")
    assert (tmp_path / "results.json").exists() and (tmp_path / "results.csv").exists()
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "failed (exit 1)" in md and "2.00x" in md and "pair:PASS" in md and "mscclpp" in md
    assert len(out["between_run"]) == 1 and out["versions"]["torch"] == "2.11.0"


def test_plot_disambiguation_whiskers_gaps_title_and_none_stability(tmp_path):
    r_local = _make_record(60.0, backend="unfused", comm="mscclpp-ep", combine_mode="rank_local_reduce")
    r_direct = _make_record(52.0, backend="unfused", comm="mscclpp-ep", combine_mode="direct_send")
    r_eager = _make_record(75.0, backend="unfused", comm="mscclpp-ep", graph="none")
    assert len({_series_label(r_local), _series_label(r_direct), _series_label(r_eager)}) == 3

    r_unif = _make_record(60.0, backend="megamoe", volume="uniform")
    r_rag = _make_record(70.0, backend="megamoe", volume="ragged")
    r_prof = _make_record(55.0, backend="megamoe", routing="zipf", w4_profile="/tmp/custom_prof.json")
    assert _series_label(r_unif) != _series_label(r_rag) and "ragged" in _series_label(r_rag)
    assert "profile=custom_prof.json" in _series_label(r_prof)

    agg_shapes = _aggregate_records(
        [_make_record(60.0, backend="megamoe", hidden=4096), _make_record(110.0, backend="megamoe", hidden=8192)]
    )
    assert (
        len(agg_shapes["balanced"]) == 2
        and any("H4096" in k for k in agg_shapes["balanced"])
        and any("H8192" in k for k in agg_shapes["balanced"])
    )

    recs = [
        _make_record(60.0, backend="megamoe", tokens_per_rank=16, sm_margin=32),
        _make_record(62.0, backend="megamoe", tokens_per_rank=16, sm_margin=32),
        _make_record(120.0, backend="megamoe", tokens_per_rank=64, sm_margin=32),
        _make_record(55.0, backend="megamoe", tokens_per_rank=16, sm_margin=16),
        _make_record(80.0, backend="megamoe", tokens_per_rank=32, sm_margin=16),
        _make_record(110.0, backend="megamoe", tokens_per_rank=64, sm_margin=16),
    ]
    agg = _aggregate_records(recs)
    labels = sorted(agg["balanced"])
    assert len(labels) == 2 and any("sm=32" in s for s in labels) and any("sm=16" in s for s in labels)
    c16 = agg["balanced"][next(s for s in labels if "sm=32" in s)][16]
    assert c16["count"] == 2 and c16["median"]["min_us"] == 60.0 and c16["median"]["max_us"] == 62.0

    r_none = _make_record(100.0, backend="unfused", split_pass=None)
    r_pass = _make_record(60.0, backend="megamoe", split_pass=True)
    agg_st = _aggregate_records([r_none, r_pass])
    assert agg_st["balanced"][_series_label(r_none)][32]["stable"] is False
    assert agg_st["balanced"][_series_label(r_pass)][32]["stable"] is True

    p_a, p_b = tmp_path / "a.json", tmp_path / "b.json"
    p_a.write_text(json.dumps(r_none), encoding="utf-8")
    p_b.write_text(json.dumps(r_pass), encoding="utf-8")
    figs = render_plots(load_summaries([p_a, p_b]), tmp_path / "figs", title="GB200 Sweep")
    assert {p.name for p in figs} == {
        "latency_median.png",
        "latency_median.svg",
        "latency_p95.png",
        "latency_p95.svg",
        "delta_pct.png",
        "delta_pct.svg",
    }
    delta_svg = (tmp_path / "figs" / "delta_pct.svg").read_text(encoding="utf-8")
    assert "<dc:date>" not in delta_svg and "GB200 Sweep" in delta_svg
    assert _series_label(r_none) in delta_svg and _series_label(r_pass) in delta_svg
    assert len(render_plots([r_unif, r_prof], tmp_path / "figs_multi")) == 6


def test_copilot_review_fixes_all_seven(tmp_path, monkeypatch):
    # 1. Pipeline YAML gates RunMoeBenchmark on recorded backendsInstalled variable (not succeeded('InstallBackends')).
    import pathlib
    import yaml

    yml_text = (pathlib.Path(__file__).resolve().parents[2] / ".azure-pipelines/mnnvl-test.yml").read_text(
        encoding="utf-8"
    )
    assert "succeeded('InstallBackends')" not in yml_text
    doc = yaml.safe_load(yml_text)
    ep_steps = next(j["steps"] for j in doc["jobs"] if j["job"] == "EpBenchmark")
    mark_idx = next(i for i, s in enumerate(ep_steps) if s.get("displayName") == "Record backend installation success")
    assert "backendsInstalled]true" in ep_steps[mark_idx]["inputs"]["script"]
    moe_step = next(s for s in ep_steps if s.get("name") == "RunMoeBenchmark")
    assert moe_step["condition"] == "and(succeededOrFailed(), eq(variables['backendsInstalled'], 'true'))"

    # 2. MegaMoE series_label includes combine_route_weights, gate_up_clamp >= 0, and activation_scale.
    m_base = _make_record(60.0, backend="megamoe")
    m_crw = _make_record(61.0, backend="megamoe", combine_route_weights=True)
    m_clamp = _make_record(62.0, backend="megamoe", gate_up_clamp=7.0)
    m_scale = _make_record(63.0, backend="megamoe", activation_dtype="fp8_static", activation_scale=0.5)
    labels = [_series_label(r) for r in (m_base, m_crw, m_clamp, m_scale)]
    assert len(set(labels)) == 4
    assert "combine_rw" in labels[1] and "clamp=7" in labels[2] and "scale=0.5" in labels[3]

    # 3. Route-file runs emit resolved tokens_per_rank, resolved_capacity_tokens, and uniform/ragged volume.
    npz = tmp_path / "uniform16.npz"
    ids16 = np.array([[i % 4, (i + 1) % 4] for i in range(16)], dtype=np.int32)
    np.savez(npz, counts=np.array([16], dtype=np.int32), ids=ids16, weights=np.full((16, 2), 0.5, dtype=np.float32))
    cfg_rf = _cfg(tokens_per_rank=128, experts_per_rank=4, volume="ragged", route_file=str(npz), warmup=1, iterations=2)
    clk = [0.0]
    s_rf = run_benchmark(
        cfg_rf,
        rank=0,
        device="cpu",
        backend=_MockLayer(cfg_rf, 0, "cpu", clock=clk),
        inputs=np.ones((16, 128), dtype=np.float32),
        event_factory=_SpyEventFactory(clk),
        dist_ops=_SpyDistOps(1),
    )
    assert s_rf["config"]["tokens_per_rank"] == 16
    assert s_rf["config"]["resolved_capacity_tokens"] == 16
    assert s_rf["config"]["volume"] == "uniform"

    # 4 & 6. Provenance-aware grouping in plot.py & summarize.py + explicit unavailable --baseline returns None.
    r_p1 = _make_record(100.0, backend="unfused", comm="mscclpp-ep")
    r_p1["metadata"]["provenance"]["route_sha256"] = "a" * 64
    r_p2 = _make_record(50.0, backend="megamoe")
    r_p2["metadata"]["provenance"]["route_sha256"] = "b" * 64
    r_unv = _make_record(80.0, backend="unfused", comm="mscclpp-ep")
    r_unv["metadata"]["provenance"] = {}

    agg_prov = _aggregate_records([r_p1, r_p2, r_unv])
    prov_labels = list(agg_prov["balanced"])
    assert len(prov_labels) == 3
    assert any("route=aaaaaaaa" in lbl for lbl in prov_labels)
    assert any("route=bbbbbbbb" in lbl for lbl in prov_labels)
    assert any("route=unverified" in lbl for lbl in prov_labels)

    sum_dir = tmp_path / "sum_prov"
    sum_dir.mkdir()
    for name, rec in (("a", r_p1), ("b", r_p2), ("c", r_unv)):
        (sum_dir / f"{name}.json").write_text(json.dumps(rec), encoding="utf-8")
    out_prov = summarize_directory(sum_dir)
    # Different route_sha256 runs must never merge into between_run or compare against each other.
    assert out_prov["between_run"] == {}
    by_case = {r["case"]: r for r in out_prov["results"]}
    assert by_case["a"]["speedup_vs_baseline"] == pytest.approx(1.0)
    assert by_case["b"]["speedup_vs_baseline"] == pytest.approx(1.0)
    assert "route=aaaaaaaa" in (sum_dir / "summary.md").read_text(encoding="utf-8")

    # Explicit --baseline that is absent must NOT fall back to mscclpp or first row.
    out_miss = summarize_directory(sum_dir, baseline="nonexistent-backend")
    assert all(r["speedup_vs_baseline"] is None for r in out_miss["results"])

    # 5. nccl-ep throughput skips synthetic capacity_tokens % 2 check when route_file is provided.
    MoEBenchConfig(
        world_size=4,
        gpus_per_node=4,
        comm="nccl-ep",
        comm_mode="throughput",
        tokens_per_rank=3,
        route_file=str(npz),
        graph="none",
    ).validate()

    # 7. UnfusedMoELayer propagates actual dispatch receive-buffer stride into FlashInferCompute.set_expert_stride().
    strides_seen: list[int] = []

    class _StrideComm:
        adapt_layout = False
        combine_buffer = None

        def setup(self, config, rank, inputs, topk_ids, topk_weights, recv, expert_output, output) -> None:
            self.output = output

        def dispatch(self):
            # Simulate a runtime-owned expert-major buffer with stride 24 (!= world * tokens = 8).
            return np.zeros((2, 24, 128), dtype=np.float32), [2, 3]

        def combine(self) -> None:
            pass

        def metadata(self):
            return {"communication_backend": "mock-stride-comm"}

        def close(self) -> None:
            pass

    class _StrideCompute:
        def setup(self, config, rank, counts, device, *, max_tokens_per_rank=None) -> None:
            self.counts = list(counts)

        def set_expert_stride(self, stride: int) -> None:
            strides_seen.append(stride)

        def compute(self, tokens, out):
            return out

        def metadata(self, *, routed: bool = False):
            return {"compute_backend": "mock-stride-compute"}

    layer_s = UnfusedMoELayer(_cfg(layout="expert_major"), 0, "cpu", comm=_StrideComm(), compute=_StrideCompute())
    layer_s.setup(
        np.ones((4, 128), dtype=np.float32),
        np.zeros((4, 2), dtype=np.int64),
        np.full((4, 2), 0.5, dtype=np.float32),
        local_counts=[2, 3],
    )
    assert strides_seen == [24]

    # Direct FlashInferCompute.set_expert_stride + compute() stride mismatch guard.
    recorded_i64: list[list[int]] = []
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch(recorded_i64))
    fi = FlashInferCompute()
    fi.counts, fi.rows, fi._device, fi._expert_stride = [2, 3], 5, "cpu", 0
    fi.set_expert_stride(24)
    assert recorded_i64 == [[0, 1, 24, 25, 26]]
    with pytest.raises(ValueError, match="does not match initialized stride 24"):
        fi.compute(SimpleNamespace(ndim=3, shape=(2, 16, 128)), SimpleNamespace())
