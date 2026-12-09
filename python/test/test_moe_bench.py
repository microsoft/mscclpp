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
from mscclpp_benchmark.moe_bench.backends.comm_deepep import DeepEPComm
from mscclpp_benchmark.moe_bench.backends.comm_mscclpp import MscclppEPComm
from mscclpp_benchmark.moe_bench.backends.comm_nccl import NcclEPComm
from mscclpp_benchmark.moe_bench.backends.compute_flashinfer import FlashInferCompute, _parse_version
from mscclpp_benchmark.moe_bench.backends.unfused import UnfusedMoELayer, _create_comm, simulated_gemm_output
from mscclpp_benchmark.moe_bench.config import ROUTING_PRESETS, parse_comm_blocks
from mscclpp_benchmark.moe_bench.reference import (
    CHECK_ATOL,
    CHECK_RTOL,
    ROUNDING_SLACK,
    _wire_roundtrip_torch,
    compare_outputs,
)
from mscclpp_benchmark.moe_bench.results import (
    extract_kernel_profile,
    format_summary,
    stability_diagnostics,
    summarize_kernel_profile,
)
from mscclpp_benchmark.moe_bench.routing import generate_routing, load_summary, send_counts, traffic_summary
from mscclpp_benchmark.moe_bench.runner import (
    _torch_kernel_profiler,
    detect_distributed_env,
    execute_timed_loop,
    main as runner_main,
    resolve_rendezvous,
)


def _cfg(**kw) -> MoEBenchConfig:
    defaults = dict(tokens_per_rank=4, hidden=128, intermediate=128, experts_per_rank=2, top_k=2, graph="none")
    return MoEBenchConfig(**{**defaults, **kw})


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


class _MockTensor:
    """Shared lightweight NumPy-backed tensor mock for CPU tests of Torch quantization/comm adapters."""

    def __init__(self, arr: np.ndarray, *, dtype: str = "bfloat16", device: str = "cuda:0") -> None:
        self.arr = (
            np.asarray(arr, dtype=np.float32) if np.issubdtype(np.asarray(arr).dtype, np.floating) else np.asarray(arr)
        )
        self.shape = self.arr.shape
        self.dtype = dtype
        self.device = device
        self.copy_calls = 0

    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        return _MockTensor(self.arr.astype(np.float32), dtype="float32", device=self.device)

    def view(self, *s):
        if len(s) == 1 and isinstance(s[0], str):
            return _MockTensor(self.arr, dtype=s[0], device=self.device)
        return _MockTensor(self.arr.reshape(*s), dtype=self.dtype, device=self.device)

    def reshape(self, *s):
        return self.view(*s)

    def reshape_as(self, other):
        return _MockTensor(self.arr.reshape(other.shape), dtype=self.dtype, device=self.device)

    def abs(self):
        return _MockTensor(np.abs(self.arr), dtype=self.dtype, device=self.device)

    def amax(self, dim=-1):
        return _MockTensor(np.max(self.arr, axis=dim), dtype=self.dtype, device=self.device)

    def clamp(self, min=None, max=None):
        return _MockTensor(np.clip(self.arr, min, max), dtype=self.dtype, device=self.device)

    def unsqueeze(self, dim):
        return _MockTensor(np.expand_dims(self.arr, axis=dim), dtype=self.dtype, device=self.device)

    def copy_(self, other):
        self.copy_calls += 1
        src = other.arr if isinstance(other, _MockTensor) else np.asarray(other)
        self.arr = src.copy()
        return self

    def __mul__(self, other):
        rhs = other.arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self.arr * rhs, dtype=self.dtype, device=self.device)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        rhs = other.arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self.arr / rhs, dtype=self.dtype, device=self.device)

    def __rtruediv__(self, other):
        lhs = other.arr if isinstance(other, _MockTensor) else other
        return _MockTensor(lhs / self.arr, dtype=self.dtype, device=self.device)

    def __add__(self, other):
        rhs = other.arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self.arr + rhs, dtype=self.dtype, device=self.device)

    def __sub__(self, other):
        rhs = other.arr if isinstance(other, _MockTensor) else other
        return _MockTensor(self.arr - rhs, dtype=self.dtype, device=self.device)

    def __neg__(self):
        return _MockTensor(-self.arr, dtype=self.dtype, device=self.device)

    def to(self, dtype):
        return _MockTensor(self.arr, dtype=dtype, device=self.device)

    def contiguous(self):
        return self

    def item(self):
        return int(self.arr.ravel()[0])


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

    def __getitem__(self, item):
        return _FakeTensor(self.shape, dtype=self.dtype, device=self.device, arr=self.arr)

    def __truediv__(self, other):
        return self


def _make_fake_torch() -> SimpleNamespace:
    import contextlib

    def _device(arg, idx=None):
        if idx is not None:
            return SimpleNamespace(type=arg, index=idx)
        if isinstance(arg, str) and ":" in arg:
            t, i = arg.split(":", 1)
            return SimpleNamespace(type=t, index=int(i))
        return SimpleNamespace(type=str(arg), index=0)

    @contextlib.contextmanager
    def _noop_dev(dev):
        yield

    return SimpleNamespace(
        __version__="2.9.0",
        version=SimpleNamespace(cuda="13.0"),
        int64="torch.int64",
        int32="torch.int32",
        uint8="torch.uint8",
        float8_e4m3fn="torch.float8_e4m3fn",
        float32="torch.float32",
        device=_device,
        cuda=SimpleNamespace(
            is_available=lambda: False,
            device=_noop_dev,
            get_device_name=lambda dev=None: "NVIDIA GB300",
        ),
        Generator=lambda device=None: SimpleNamespace(manual_seed=lambda s: None),
        from_numpy=lambda arr: _FakeTensor(arr.shape, dtype=str(arr.dtype), device="cpu", arr=arr),
        empty=lambda shape, dtype=None, device=None: _FakeTensor(shape, dtype=str(dtype), device=str(device)),
        empty_like=lambda t: _FakeTensor(t.shape, dtype=t.dtype, device=t.device),
        randn=lambda shape, dtype=None, device=None, generator=None: _FakeTensor(
            shape, dtype=str(dtype), device=str(device)
        ),
    )


class _MockRoutedComm:
    def __init__(self) -> None:
        self.adapt_layout, self.route_id_base, self.closed = True, 0, False
        self.received_recv_arg = self.received_expert_out_arg = "unset"

    def setup(self, config, rank, inputs, topk_ids, topk_weights, recv, expert_output, output) -> None:
        self.received_recv_arg, self.received_expert_out_arg = recv, expert_output
        self.inputs, self.output = inputs, output
        self.route_ids, self.route_weights = topk_ids.copy(), topk_weights.copy()
        self.route_valid_rows = np.ones(inputs.shape[0], dtype=bool)
        self.combine_buffer = _SpyArray(np.full_like(inputs, -999.0))
        self.native_tokens = np.empty_like(inputs)

    def dispatch(self):
        np.copyto(self.native_tokens, self.inputs)
        return self.native_tokens, None

    def combine(self) -> None:
        np.copyto(self.output, self.combine_buffer.data)

    def metadata(self):
        return {"communication_backend": "mock-mscclpp-ep", "combine_mode": "rank_local_reduce"}

    def close(self) -> None:
        self.closed = True


class _MockRoutedCompute:
    def __init__(self) -> None:
        self.routed_calls = self.expert_major_calls = 0

    def setup(self, config, rank, counts, device) -> None:
        self.counts, self.rows = list(counts), sum(counts)

    def compute(self, tokens, out):
        self.expert_major_calls += 1
        np.copyto(out, tokens)
        return out

    def compute_routed(self, tokens, routes, weights, out):
        self.routed_calls += 1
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


def test_registry_and_cli_defaults(monkeypatch):
    assert "unfused" in list_backends()
    monkeypatch.setitem(_REGISTRY, "test-custom-moe", lambda c, r, d: _MockLayer(c, r, d, clock=[0.0]))
    cfg = _cfg(backend="test-custom-moe")
    assert isinstance(create_layer_backend("test-custom-moe", cfg, 0, None), _MockLayer)
    with pytest.raises(ValueError, match="Unknown MoE backend"):
        create_layer_backend("missing", cfg, 0, None)

    assert len(ROUTING_PRESETS) == 11
    assert _parse_version("0.7.2+cu130") >= (0, 7, 1) and _parse_version("4.8.1.dev0") >= (4, 8, 0)

    parser = build_parser()
    base = config_from_args(parser.parse_args([]), world_size=8, gpus_per_node=8)
    assert (base.experts_per_rank, base.num_experts, base.top_k, base.combine_mode) == (
        16,
        128,
        8,
        "rank_local_reduce",
    )
    ov = config_from_args(
        parser.parse_args(["--num-experts", "64", "--combine-mode", "direct_send", "--routing", "zipf_skewed"]),
        world_size=8,
        gpus_per_node=8,
    )
    assert (ov.experts_per_rank, ov.combine_mode, ov.routing) == (8, "direct_send", "zipf_skewed")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"world_size": 4, "gpus_per_node": 4, "layout": "rank_major", "combine_mode": "direct_send"}, "direct_send"),
        ({"world_size": 4, "gpus_per_node": 4, "comm": "nccl-ep", "combine_mode": "direct_send"}, "direct_send"),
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
        ({"compute": "identity", "autotune": True}, "--compute identity"),
        ({"rtol": float("nan")}, "rtol"),
        ({"rtol": -1e-4}, "rtol"),
        ({"atol": float("-inf")}, "atol"),
        ({"atol": True}, "atol"),
    ],
)
def test_config_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MoEBenchConfig(**kwargs).validate()
    MoEBenchConfig(rtol=0.0, atol=0.0).validate()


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
        resolve_rendezvous(16, 8, {})
    assert resolve_rendezvous(16, 8, {"SLURM_LAUNCH_NODE_IPADDR": "198.51.100.10"}) == ("198.51.100.10", "29500")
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


def test_ragged_volume_and_reference_checker():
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


def test_unfused_comm_and_flashinfer_contracts(monkeypatch):
    comm, compute = _MockRoutedComm(), _MockRoutedCompute()
    layer = UnfusedMoELayer(_cfg(layout="rank_major"), 0, "cpu", comm=comm, compute=compute)
    x = np.random.default_rng(0).standard_normal((4, 128)).astype(np.float32)
    ids = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.int64)
    w = np.array([[0.3, 0.7], [0.6, 0.4], [0.25, 0.75], [0.8, 0.2]], dtype=np.float32)
    layer.setup(x, ids, w, local_counts=[4, 4])

    assert layer.recv is None and layer.expert_output is None and comm.received_recv_arg is None
    meta = layer.metadata()
    assert not meta["expert_major_buffers_allocated"] and meta["routed_compute_path"]
    assert meta["compute_output_layout"] == "bf16_native_routed_weighted"
    out = layer.run_layer(x, ids, w)
    expected = sum(x * (ids[:, s : s + 1] + 1).astype(np.float32) * w[:, s : s + 1] for s in range(2))
    assert np.allclose(comm.combine_buffer.data, expected, atol=1e-5) and np.allclose(out, expected, atol=1e-5)
    assert compute.routed_calls >= 2 and compute.expert_major_calls == 0
    layer.close()
    assert comm.closed

    comm_i, comp_i = _MockRoutedComm(), _MockRoutedCompute()
    idle = UnfusedMoELayer(_cfg(layout="rank_major", top_k=1), 0, "cpu", comm=comm_i, compute=comp_i)
    ix, iids, iw = (
        np.ones((4, 128), dtype=np.float32),
        np.full((4, 1), -1, dtype=np.int64),
        np.zeros((4, 1), dtype=np.float32),
    )
    idle.setup(ix, iids, iw, local_counts=[0, 0])
    for _ in range(5):
        idle.run_layer(ix, iids, iw)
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
    ft = _make_fake_torch()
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

    fi = FlashInferCompute()
    fi.rows, fi._expert_stride = 5, 24
    with pytest.raises(ValueError, match="does not match initialized stride 24"):
        fi.compute(SimpleNamespace(ndim=3, shape=(2, 16, 128)), SimpleNamespace())


def test_timed_loop_runner_stability_and_cuda_inputs(tmp_path, monkeypatch):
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
        backend="mock-layer",
        tokens_per_rank=8,
        graph="layer",
        graph_batch=1,
        graph_timing="steady-state",
        warmup=2,
        iterations=6,
        flush_l2=True,
    )
    bg = _MockLayer(cfg_g, 0, "cpu", clock=clk_g)
    bg.setup(x, ids, w)
    assert bg.capture_graph("layer", 1) is True
    ev_g, dist_g = _SpyEventFactory(clk_g), _SpyDistOps(1)
    flush_calls = [0]
    totals_g, phases_g, _ = execute_timed_loop(
        bg,
        x,
        ids,
        w,
        cfg_g,
        event_factory=ev_g,
        dist_ops=dist_g,
        has_layer_graph=True,
        flush_l2_fn=lambda: flush_calls.__setitem__(0, flush_calls[0] + 1),
    )
    assert bg.replay_calls == 9 and dist_g.barrier_calls == 1 and ev_g.sync_calls == 3 and phases_g is None
    assert flush_calls[0] == 6
    assert all(pytest.approx(40.0) == t for t in totals_g)

    clk_r = [0.0]
    c_chk = _cfg(
        tokens_per_rank=8, warmup=2, iterations=10, check=True, flush_l2=True, json_output=str(tmp_path / "out.json")
    )
    s = run_benchmark(
        c_chk,
        rank=0,
        device="cpu",
        backend=_MockLayer(c_chk, 0, "cpu", clock=clk_r),
        inputs=x.copy(),
        event_factory=_SpyEventFactory(clk_r),
        dist_ops=_SpyDistOps(1),
    )
    assert s["correctness"]["status"] == "passed" and set(s["correctness"]["checks"]) == {
        "initial",
        "changed_input",
        "after_timing",
    }
    assert s["stability"]["split_prefix_pass"] is True and not s["metadata"]["timing_methodology"]["per_iter_barrier"]
    assert s["metadata"]["timing_methodology"]["flush_l2"] is True
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["schema_version"] == 1
    assert stability_diagnostics([100.0] * 10 + [140.0] * 10)["split_prefix_pass"] is False

    stale_c = _cfg(
        backend="mock-layer", tokens_per_rank=8, graph="layer", graph_batch=2, warmup=1, iterations=4, check=True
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
    assert seen["device"].type == "cuda" and seen["device"].index == 2
    assert seen["ids"].device == seen["device"] and seen["ids"].dtype == "torch.int64"
    assert seen["weights"].device == seen["device"] and seen["weights"].dtype == "torch.float32"


def test_flashinfer_autotune_reporting_teardown_and_cuda_device_ctx(tmp_path, monkeypatch):
    # 1. FlashInfer autotune context enters flashinfer.autotuner.autotune(tune_mode=True) and records metadata.
    import contextlib

    tune_calls: list[bool] = []

    @contextlib.contextmanager
    def _fake_autotune(*, tune_mode: bool = False):
        tune_calls.append(tune_mode)
        yield

    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", SimpleNamespace(autotune=_fake_autotune))
    fi = FlashInferCompute()
    fi._autotune = True
    with fi.autotune_context():
        pass
    assert tune_calls == [True] and fi.metadata()["autotune"] is True

    # Missing flashinfer.autotuner fails with clear RuntimeError when autotune=True.
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", None)
    with pytest.raises(RuntimeError, match="flashinfer.autotuner"):
        with fi.autotune_context():
            pass

    # 2. Rank-0 write_json error propagates via all_gather_object to ALL ranks before finally: close() (no hang).
    events_log: list[str] = []

    class _CloseTrackLayer(_MockLayer):
        def close(self) -> None:
            events_log.append("close")

    class _SyncCheckDist(_SpyDistOps):
        def all_gather_object(self, obj):
            if obj is None or isinstance(obj, str):
                events_log.append(f"gather_err:{obj}")
                return [obj] if self.world_size == 1 else [obj, None]
            return super().all_gather_object(obj)

        def barrier(self) -> None:
            events_log.append("barrier")
            super().barrier()

    clk_w = [0.0]
    cfg_w = _cfg(
        backend="test-write-err",
        world_size=2,
        gpus_per_node=2,
        tokens_per_rank=4,
        warmup=1,
        iterations=2,
        json_output=str(tmp_path / "x.json"),
    )
    monkeypatch.setitem(_REGISTRY, "test-write-err", lambda c, r, d: _CloseTrackLayer(c, r, d, clock=clk_w))
    with mock.patch("mscclpp_benchmark.moe_bench.runner.write_json", side_effect=OSError("disk full")):
        with pytest.raises(RuntimeError, match="OSError: disk full"):
            run_benchmark(
                cfg_w,
                rank=0,
                device="cpu",
                inputs=np.ones((4, 128), dtype=np.float32),
                event_factory=_SpyEventFactory(clk_w),
                dist_ops=_SyncCheckDist(world_size=2),
            )
    # Gather of write error happened BEFORE close(), and no post-write barrier hung!
    assert any(e.startswith("gather_err:OSError") for e in events_log)
    assert events_log[-1] == "close"
    assert events_log.count("barrier") == 1  # only post-warmup barrier

    # Verify rank 1 also raises when rank 0 reports a write_json error.
    r1_log: list[str] = []

    class _Rank1Dist(_SpyDistOps):
        def all_gather_object(self, obj):
            if obj is None or isinstance(obj, str):
                r1_log.append(f"gather_err:{obj}")
                return ["OSError: disk full", obj]
            return super().all_gather_object(obj)

    clk_r1 = [0.0]
    monkeypatch.setitem(_REGISTRY, "test-write-err", lambda c, r, d: _CloseTrackLayer(c, r, d, clock=clk_r1))
    with pytest.raises(RuntimeError, match="OSError: disk full"):
        run_benchmark(
            cfg_w,
            rank=1,
            device="cpu",
            inputs=np.ones((4, 128), dtype=np.float32),
            event_factory=_SpyEventFactory(clk_r1),
            dist_ops=_Rank1Dist(world_size=2),
        )
    assert r1_log == ["gather_err:None"]

    # Verify rank-0 print() failure (e.g. BrokenPipeError) also propagates before close() with no extra barrier.
    print_log: list[str] = []

    class _PrintDist(_SpyDistOps):
        def all_gather_object(self, obj):
            if obj is None or isinstance(obj, str):
                print_log.append(f"gather_err:{obj}")
                return [obj, None]
            return super().all_gather_object(obj)

        def barrier(self) -> None:
            print_log.append("barrier")
            super().barrier()

    clk_p = [0.0]
    monkeypatch.setitem(_REGISTRY, "test-write-err", lambda c, r, d: _CloseTrackLayer(c, r, d, clock=clk_p))
    with mock.patch("builtins.print", side_effect=BrokenPipeError("pipe closed")):
        with pytest.raises(RuntimeError, match="BrokenPipeError: pipe closed"):
            run_benchmark(
                cfg_w,
                rank=0,
                device="cpu",
                inputs=np.ones((4, 128), dtype=np.float32),
                event_factory=_SpyEventFactory(clk_p),
                dist_ops=_PrintDist(world_size=2),
            )
    assert any(e.startswith("gather_err:BrokenPipeError") for e in print_log) and print_log.count("barrier") == 1

    # 3. String ("cuda:1"), int (2), and torch.device CUDA targets enter torch.cuda.device and use current_stream(dev).
    dev_ctx_log: list[str] = []
    stream_devs: list[Any] = []

    @contextlib.contextmanager
    def _fake_cuda_device(dev):
        dev_ctx_log.append(f"enter:{dev.type}:{dev.index}")
        try:
            yield
        finally:
            dev_ctx_log.append(f"exit:{dev.type}:{dev.index}")

    ft = _make_fake_torch()
    clk_d = [0.0]
    fake_stream = SimpleNamespace(synchronize=lambda: None)
    ft.cuda = SimpleNamespace(
        device=_fake_cuda_device,
        current_stream=lambda dev=None: (stream_devs.append(dev), fake_stream)[1],
        Event=lambda enable_timing=True: _FakeEvent(clk_d),
    )
    monkeypatch.setitem(sys.modules, "torch", ft)

    class _DevInspect(_MockLayer):
        def setup(self, inputs, topk_ids, topk_weights, *, active_tokens=None, local_counts=None) -> None:
            dev_ctx_log.append("setup")
            self.inputs = self.output = inputs

        def run_layer(self, inputs, topk_ids, topk_weights, *, events=None):
            self.clock[0] += 0.020
            return self.output

        def supports_phases(self) -> bool:
            return False

    cfg_d = _cfg(backend="test-dev-ctx", tokens_per_rank=4, warmup=1, iterations=2)
    monkeypatch.setitem(_REGISTRY, "test-dev-ctx", lambda c, r, d: _DevInspect(c, r, d, clock=clk_d))
    for target, expected_idx in (("cuda:1", 1), (2, 2), (SimpleNamespace(type="cuda", index=3), 3)):
        dev_ctx_log.clear()
        stream_devs.clear()
        run_benchmark(
            cfg_d,
            rank=0,
            device=target,
            inputs=_FakeTensor((4, 128), dtype="bfloat16", device=target, arr=np.ones((4, 128), dtype=np.float32)),
            dist_ops=_SpyDistOps(1),
        )
        assert dev_ctx_log == [f"enter:cuda:{expected_idx}", "setup", f"exit:cuda:{expected_idx}"]
        assert len(stream_devs) == 1 and stream_devs[0].type == "cuda" and stream_devs[0].index == expected_idx


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"routing": "lognormal", "expert_placement": "invalid"}, "expert_placement"),
        ({"routing": "lognormal", "placement_noise": -0.1}, "placement_noise"),
        ({"routing": "lognormal", "placement_noise": float("nan")}, "placement_noise"),
        ({"routing": "lognormal", "placement_noise": True}, "placement_noise"),
        ({"routing": "balanced", "expert_placement": "balanced"}, "expert_placement='balanced'"),
        (
            {"world_size": 4, "gpus_per_node": 4, "routing": "hot_last_rank", "expert_placement": "balanced"},
            "expert_placement='balanced'",
        ),
        (
            {"world_size": 4, "gpus_per_node": 4, "routing": "idle_half", "expert_placement": "balanced"},
            "expert_placement='balanced'",
        ),
        (
            {"world_size": 4, "gpus_per_node": 4, "routing": "local_heavy", "expert_placement": "balanced"},
            "expert_placement='balanced'",
        ),
        (
            {"world_size": 4, "gpus_per_node": 4, "routing": "remote_heavy", "expert_placement": "balanced"},
            "expert_placement='balanced'",
        ),
        (
            {"world_size": 8, "gpus_per_node": 4, "routing": "intra_node_heavy", "expert_placement": "balanced"},
            "expert_placement='balanced'",
        ),
        (
            {"world_size": 8, "gpus_per_node": 4, "routing": "cross_node_heavy", "expert_placement": "balanced"},
            "expert_placement='balanced'",
        ),
    ],
)
def test_expert_placement_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MoEBenchConfig(**kwargs).validate()


def test_balanced_expert_placement_behavior_and_noise():
    def _collect_load(cfg: MoEBenchConfig):
        counts = np.zeros(cfg.num_experts, dtype=np.int64)
        for r in range(cfg.world_size):
            plan = generate_routing(cfg, r)
            assert plan.topk_ids.shape == (cfg.tokens_per_rank, cfg.top_k)
            assert (plan.topk_ids >= 0).all() and (plan.topk_ids < cfg.num_experts).all()
            assert (np.diff(np.sort(plan.topk_ids, axis=1), axis=1) > 0).all()
            assert np.allclose(plan.topk_weights.sum(axis=1), 1.0, atol=1e-6)
            assert np.array_equal(plan.topk_ids, generate_routing(cfg, r).topk_ids)
            counts += np.bincount(plan.topk_ids.ravel(), minlength=cfg.num_experts)
        return load_summary(counts.tolist(), cfg.world_size)

    # Lognormal (sigma=1.2): balanced placement slashes rank imbalance while preserving heavy expert skew.
    base = dict(
        world_size=16,
        gpus_per_node=8,
        tokens_per_rank=128,
        experts_per_rank=8,
        top_k=8,
        routing="lognormal",
        lognormal_sigma=1.2,
        seed=42,
    )
    ld_default = _collect_load(MoEBenchConfig(**base, expert_placement="default"))
    ld_bal_0 = _collect_load(MoEBenchConfig(**base, expert_placement="balanced", placement_noise=0.0))
    ld_bal_15 = _collect_load(MoEBenchConfig(**base, expert_placement="balanced", placement_noise=0.15))
    ld_bal_50 = _collect_load(MoEBenchConfig(**base, expert_placement="balanced", placement_noise=0.5))

    assert ld_bal_15["rank_max_over_mean"] < ld_default["rank_max_over_mean"]
    assert ld_bal_0["rank_max_over_mean"] <= ld_bal_50["rank_max_over_mean"]
    # Orthogonal placement: sorted per-expert token count multiset is identical across all placements!
    assert sorted(ld_default["assignments_per_expert"]) == sorted(ld_bal_0["assignments_per_expert"])
    assert sorted(ld_default["assignments_per_expert"]) == sorted(ld_bal_15["assignments_per_expert"])
    assert sorted(ld_default["assignments_per_expert"]) == sorted(ld_bal_50["assignments_per_expert"])
    mean_exp = sum(ld_bal_15["assignments_per_expert"]) / (16 * 8)
    assert ld_bal_15["max_expert_routes"] / mean_exp > 2.5

    # Works across all 4 popularity-profile presets and world_size=1 (including top_k == num_experts with zero tail).
    for preset in ("zipf", "zipf_skewed", "hot_experts", "lognormal"):
        _collect_load(
            MoEBenchConfig(
                world_size=8,
                gpus_per_node=4,
                tokens_per_rank=32,
                experts_per_rank=4,
                top_k=4,
                routing=preset,
                expert_placement="balanced",
                placement_noise=0.15,
                seed=7,
            )
        )
        _collect_load(
            MoEBenchConfig(
                world_size=1,
                gpus_per_node=1,
                tokens_per_rank=16,
                experts_per_rank=4,
                top_k=4,
                routing=preset,
                expert_placement="balanced",
                placement_noise=0.15,
                seed=7,
            )
        )

    # CLI flags parse cleanly into MoEBenchConfig.
    args = build_parser().parse_args(
        [
            "--routing",
            "lognormal",
            "--lognormal-sigma",
            "1.2",
            "--expert-placement",
            "balanced",
            "--placement-noise",
            "0.2",
        ]
    )
    cfg_cli = config_from_args(args, world_size=4, gpus_per_node=4)
    assert cfg_cli.expert_placement == "balanced" and cfg_cli.placement_noise == pytest.approx(0.2)


def test_ep_wire_and_grid_cli_parsing():
    assert parse_comm_blocks(None) is None
    assert parse_comm_blocks("32") == 32
    assert parse_comm_blocks("64, 62") == (64, 62)
    assert parse_comm_blocks(16) == 16
    assert parse_comm_blocks((8, 6)) == (8, 6)
    for bad in ("", "0", "-4", "1,2,3", "8,0", "abc", "8,abc", 0, (0, 2), (1, 2, 3), True):
        with pytest.raises(ValueError, match="comm-blocks"):
            parse_comm_blocks(bad)

    parser = build_parser()
    args = parser.parse_args(
        [
            "--compute",
            "none",
            "--comm",
            "mscclpp-ep",
            "--comm-mode",
            "latency",
            "--layout",
            "rank_major",
            "--dispatch-dtype",
            "fp8_e4m3_static",
            "--combine-dtype",
            "fp8_e4m3_static",
            "--fp8-scale",
            "2.5",
            "--fp8-input-mode",
            "prequantized",
            "--comm-blocks",
            "64,62",
            "--graph",
            "layer",
            "--graph-batch",
            "1",
            "--profile-kernels",
            "--flush-l2",
        ]
    )
    cfg = config_from_args(args, world_size=8, gpus_per_node=8)
    assert cfg.compute == "none"
    assert cfg.dispatch_dtype == "fp8_e4m3_static"
    assert cfg.combine_dtype == "fp8_e4m3_static"
    assert cfg.fp8_scale == pytest.approx(2.5)
    assert cfg.fp8_input_mode == "prequantized"
    assert cfg.comm_blocks == (64, 62)
    assert cfg.profile_kernels is True and cfg.flush_l2 is True

    args_scalar = parser.parse_args(["--compute", "none", "--comm-blocks", "32"])
    cfg_scalar = config_from_args(args_scalar, world_size=4, gpus_per_node=4)
    assert cfg_scalar.comm_blocks == 32


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"compute": "none", "autotune": True}, "--compute none"),
        ({"graph": "layer", "graph_batch": 2, "flush_l2": True}, "--graph-batch 1"),
        ({"comm": "deepep", "compute": "identity", "graph": "mlp"}, "--graph mlp"),
        (
            {
                "comm": "mscclpp-ep",
                "comm_mode": "latency",
                "layout": "expert_major",
                "compute": "identity",
                "dispatch_dtype": "fp8_e4m3",
                "graph": "mlp",
            },
            "--graph mlp",
        ),
        ({"dispatch_dtype": "bad"}, "dispatch_dtype"),
        ({"combine_dtype": "bad"}, "combine_dtype"),
        ({"fp8_scale": 0.0}, "fp8_scale"),
        ({"fp8_scale": -1.0}, "fp8_scale"),
        ({"fp8_scale": float("nan")}, "fp8_scale"),
        ({"fp8_scale": True}, "fp8_scale"),
        ({"fp8_input_mode": "bad"}, "fp8_input_mode"),
        ({"comm_blocks": 0}, "comm_blocks"),
        ({"comm_blocks": (4, 0)}, "comm_blocks"),
        ({"compute": "flashinfer", "dispatch_dtype": "fp8_e4m3"}, "flashinfer"),
        (
            {"compute": "flashinfer", "layout": "rank_major", "dispatch_dtype": "fp8_e4m3_static"},
            "flashinfer",
        ),
        (
            {
                "compute": "flashinfer",
                "layout": "rank_major",
                "dispatch_dtype": "fp8_e4m3_static",
                "combine_dtype": "fp8_e4m3_static",
            },
            "flashinfer",
        ),
        ({"compute": "none", "comm": "nccl-ep", "comm_blocks": 32}, "--comm-blocks"),
        (
            {"compute": "none", "comm": "mscclpp-ep", "layout": "expert_major", "dispatch_dtype": "fp8_e4m3_static"},
            "mscclpp-ep latency rank_major",
        ),
        (
            {
                "compute": "none",
                "comm": "mscclpp-ep",
                "comm_mode": "throughput",
                "layout": "rank_major",
                "dispatch_dtype": "mxfp8_e4m3",
            },
            "mscclpp-ep latency rank_major",
        ),
        (
            {"compute": "none", "comm": "nccl-ep", "layout": "rank_major", "dispatch_dtype": "fp8_e4m3_static"},
            "mscclpp-ep latency rank_major",
        ),
        (
            {
                "compute": "none",
                "comm": "nccl-ep",
                "comm_mode": "throughput",
                "graph": "none",
                "dispatch_dtype": "fp8_e4m3",
            },
            "nccl-ep --dispatch-dtype fp8_e4m3",
        ),
        (
            {
                "compute": "none",
                "comm": "nccl-ep",
                "comm_mode": "latency",
                "layout": "rank_major",
                "dispatch_dtype": "fp8_e4m3",
            },
            "nccl-ep --dispatch-dtype fp8_e4m3",
        ),
        (
            {
                "compute": "none",
                "comm": "mscclpp-ep",
                "layout": "rank_major",
                "dispatch_dtype": "bf16",
                "combine_dtype": "fp8_e4m3_static",
            },
            "fp8_e4m3 or fp8_e4m3_static",
        ),
        (
            {
                "compute": "none",
                "comm": "mscclpp-ep",
                "layout": "expert_major",
                "dispatch_dtype": "fp8_e4m3",
                "combine_dtype": "fp8_e4m3_static",
            },
            "mscclpp-ep latency rank_major",
        ),
        (
            {
                "compute": "none",
                "comm": "mscclpp-ep",
                "layout": "rank_major",
                "dispatch_dtype": "bf16",
                "fp8_input_mode": "prequantized",
            },
            "prequantized",
        ),
    ],
)
def test_ep_wire_and_grid_validation_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MoEBenchConfig(**kwargs).validate()


def test_simulated_gemm_output_all_wire_formats():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 128)).astype(np.float32)

    # bf16: identity
    out_bf16 = simulated_gemm_output(x, dispatch_dtype="bf16")
    assert out_bf16 is x

    # fp8_e4m3_static: divide by scale
    q_static = x * 2.5
    out_static = simulated_gemm_output(q_static, dispatch_dtype="fp8_e4m3_static", fp8_scale=2.5)
    assert np.allclose(out_static, x, atol=1e-5)

    # fp8_e4m3: 128-element float32 block scales
    bscales = np.full((4, 1), 0.25, dtype=np.float32)
    out_fp8 = simulated_gemm_output(
        x / 0.25, dispatch_dtype="fp8_e4m3", quant=SimpleNamespace(scale=None, block_scales=bscales)
    )
    assert np.allclose(out_fp8, x, atol=1e-5)

    # mxfp8_e4m3: 32-element uint8 UE8M0 scales (128 => 2^(128-127) = 2.0)
    ue8m0 = np.full((4, 4), 128, dtype=np.uint8)
    out_mx = simulated_gemm_output(
        x / 2.0, dispatch_dtype="mxfp8_e4m3", quant=SimpleNamespace(scale=None, block_scales=ue8m0)
    )
    assert np.allclose(out_mx, x, atol=1e-5)


def test_compute_none_pure_comm_check_phases_and_layer_graph(monkeypatch):
    class _SpyComm:
        adapt_layout = True
        route_id_base = 0

        def __init__(self, clock: list[float], *, dispatch_dtype: str = "bf16", fp8_scale: float = 1.0) -> None:
            self.clock = clock
            self.dispatch_dtype = dispatch_dtype
            self.fp8_scale = fp8_scale
            self.dispatch_calls = 0
            self.combine_calls = 0
            self.last_quant = None
            self.received_recv_arg = "unset"

        def uses_adapted_layout(self, config) -> bool:
            return True

        def setup(self, config, rank, inputs, topk_ids, topk_weights, recv, expert_output, output) -> None:
            self.received_recv_arg = recv
            self.inputs = inputs
            self.route_ids = topk_ids
            self.route_weights = topk_weights
            self.route_valid_rows = np.ones(inputs.shape[0], dtype=bool)
            self.combine_buffer = np.zeros_like(inputs, dtype=np.float32)
            self.output = output
            self.combine_dtype = config.combine_dtype

        def refresh_input(self, inputs) -> None:
            self.inputs = inputs

        def dispatch(self):
            self.dispatch_calls += 1
            self.clock[0] += 0.012
            if self.dispatch_dtype == "fp8_e4m3_static":
                self.last_quant = SimpleNamespace(scale=self.fp8_scale, block_scales=None)
                return self.inputs * self.fp8_scale, None
            self.last_quant = None
            return self.inputs, None

        def combine(self) -> None:
            self.combine_calls += 1
            self.clock[0] += 0.008
            if self.combine_dtype == "fp8_e4m3_static":
                np.copyto(self.output, self.combine_buffer / self.fp8_scale)
            else:
                np.copyto(self.output, self.combine_buffer)

        def metadata(self):
            return {"communication_backend": "spy-comm", "dispatch_dtype": self.dispatch_dtype}

        def close(self) -> None:
            pass

    # 1. --compute none with static FP8 dispatch + static FP8 combine + --check + phase reporting
    clk = [0.0]
    cfg = _cfg(
        compute="none",
        layout="rank_major",
        dispatch_dtype="fp8_e4m3_static",
        combine_dtype="fp8_e4m3_static",
        fp8_scale=2.0,
        warmup=1,
        iterations=4,
        graph="none",
        check=True,
    )
    comm = _SpyComm(clk, dispatch_dtype="fp8_e4m3_static", fp8_scale=2.0)
    layer = UnfusedMoELayer(cfg, 0, "cpu", comm=comm)
    x = np.random.default_rng(11).standard_normal((4, 128)).astype(np.float32) * 0.25

    summary = run_benchmark(
        cfg,
        rank=0,
        device="cpu",
        backend=layer,
        inputs=x,
        event_factory=_SpyEventFactory(clk),
        dist_ops=_SpyDistOps(1),
    )
    # No unnecessary expert-major buffers or accumulators allocated
    assert layer.recv is None and layer.expert_output is None and comm.received_recv_arg is None
    assert layer._accumulator is None and layer._slots is None
    assert layer.metadata()["compute_backend"] == "none"
    # Correctness passed for initial, changed_input (via refresh_input re-staging), and after_timing!
    assert summary["correctness"]["status"] == "passed"
    assert set(summary["correctness"]["checks"]) == {"initial", "changed_input", "after_timing"}
    # Phase reporting cleanly reports dispatch and combine (no compute phase)
    assert set(summary["latency"]["phases"]) == {"dispatch", "combine"}
    assert summary["latency"]["phases"]["dispatch"]["max_rank_median_us"] == pytest.approx(12.0, rel=1e-3)
    assert summary["latency"]["phases"]["combine"]["max_rank_median_us"] == pytest.approx(8.0, rel=1e-3)

    # Verify run_layer() executes pure dispatch + combine with zero compute/stage calls
    with mock.patch.object(layer, "_stage_comm_only_output", side_effect=AssertionError("must not stage in run_layer")):
        d0, c0 = comm.dispatch_calls, comm.combine_calls
        layer.run_layer(x, layer.topk_ids, layer.topk_weights)
        assert comm.dispatch_calls == d0 + 1 and comm.combine_calls == c0 + 1

    # 2. --compute none with --graph layer captures pure dispatch+combine graph
    import contextlib

    captured_ops: list[str] = []

    class _FakeGraph:
        def __init__(self) -> None:
            self.replays = 0

        def replay(self) -> None:
            self.replays += 1
            captured_ops.append("replay")

    @contextlib.contextmanager
    def _fake_graph_ctx(g, stream=None):
        yield

    ft = _make_fake_torch()
    ft.cuda = SimpleNamespace(
        current_stream=lambda dev=None: SimpleNamespace(name="s"),
        CUDAGraph=_FakeGraph,
        graph=_fake_graph_ctx,
        synchronize=lambda dev=None: None,
    )
    monkeypatch.setitem(sys.modules, "torch", ft)
    clk_g = [0.0]
    cfg_g = _cfg(compute="none", layout="rank_major", graph="layer", graph_batch=3)
    comm_g = _SpyComm(clk_g)
    layer_g = UnfusedMoELayer(cfg_g, 0, "cpu", comm=comm_g)
    layer_g.setup(x, layer.topk_ids, layer.topk_weights, local_counts=[4, 4])
    d_before, c_before = comm_g.dispatch_calls, comm_g.combine_calls
    assert layer_g.capture_graph("layer", 3) is True
    assert comm_g.dispatch_calls == d_before + 3 and comm_g.combine_calls == c_before + 3
    assert layer_g.supports_phases() is False
    layer_g.replay_graph()
    assert captured_ops == ["replay"]


def test_profile_kernels_and_flush_l2(tmp_path, monkeypatch):
    # 1. Template-arg stripping prevents combineKernel<DispatchLayout::RANK_MAJOR> from counting as dispatch
    r0_events = [
        SimpleNamespace(key="dispatchKernel<DispatchLayout::RANK_MAJOR>", count=10, self_device_time_total=120.0),
        SimpleNamespace(key="combineKernel<DispatchLayout::RANK_MAJOR>", count=10, self_device_time_total=80.0),
        SimpleNamespace(key="someAuxKernel", count=10, self_device_time_total=20.0),
    ]
    r1_events = [
        SimpleNamespace(key="dispatchKernel<DispatchLayout::RANK_MAJOR>", count=10, self_device_time_total=160.0),
        SimpleNamespace(key="combineKernel<DispatchLayout::RANK_MAJOR>", count=10, self_device_time_total=100.0),
        SimpleNamespace(key="someAuxKernel", count=10, self_device_time_total=30.0),
    ]
    kp0, kp1 = extract_kernel_profile(r0_events), extract_kernel_profile(r1_events)
    assert kp0["dispatch_us"] == pytest.approx(12.0) and kp0["combine_us"] == pytest.approx(8.0)
    agg = summarize_kernel_profile([kp0, kp1], profile_iterations=10, flush_l2=True)
    assert agg["dispatch"] == {
        "avg_us": pytest.approx(14.0),
        "min_us": pytest.approx(12.0),
        "max_us": pytest.approx(16.0),
    }
    assert agg["combine"] == {"avg_us": pytest.approx(9.0), "min_us": pytest.approx(8.0), "max_us": pytest.approx(10.0)}
    assert agg["kernels"][0]["name"] == "dispatchKernel<DispatchLayout::RANK_MAJOR>"

    # 2. End-to-end run_benchmark with injected kernel_profiler across graph modes (none, mlp, layer)
    for graph_mode in ("none", "mlp", "layer"):
        clk = [0.0]
        cfg = _cfg(
            backend="test-prof",
            world_size=2,
            gpus_per_node=2,
            graph=graph_mode,
            graph_batch=1 if graph_mode == "layer" else 2,
            warmup=1,
            iterations=4,
            profile_kernels=True,
            flush_l2=True,
            json_output=str(tmp_path / f"prof_{graph_mode}.json"),
        )
        prof_calls: list[dict] = []
        dist_ops = _SpyDistOps(world_size=2)

        def _mock_profiler(step_fn, num_iters, *, flush_l2, dist_ops, device):
            # Main timed loop must already be finished before profiler runs (1 barrier after warmup)
            assert dist_ops.barrier_calls == 1
            step_fn()
            prof_calls.append({"num_iters": num_iters, "flush_l2": flush_l2})
            return r0_events

        layer = _MockLayer(cfg, 0, "cpu", clock=clk)
        summary = run_benchmark(
            cfg,
            rank=0,
            device="cpu",
            backend=layer,
            inputs=np.ones((4, 128), dtype=np.float32),
            event_factory=_SpyEventFactory(clk),
            dist_ops=dist_ops,
            kernel_profiler=_mock_profiler,
        )
        assert prof_calls == [{"num_iters": 4, "flush_l2": True}]
        assert summary["kernel_profile"]["dispatch"]["avg_us"] == pytest.approx(12.0)
        assert summary["kernel_profile"]["combine"]["avg_us"] == pytest.approx(8.0)
        assert summary["kernel_profile"]["flush_l2"] is True
        written = json.loads((tmp_path / f"prof_{graph_mode}.json").read_text(encoding="utf-8"))
        assert written["kernel_profile"]["dispatch"]["avg_us"] == pytest.approx(12.0)
        text_out = format_summary(summary)
        assert "Kernel profile (Kineto, 4 iters, flush_l2=True):" in text_out
        assert "Dispatch kernels:" in text_out and "Combine kernels:" in text_out

    # 3. _torch_kernel_profiler with mocked torch.profiler exercises L2 flush + per-iter barrier when world_size > 1
    import contextlib

    zero_calls = [0]
    step_calls = [0]
    prof_steps = [0]

    class _FakeL2Buf:
        def zero_(self):
            zero_calls[0] += 1
            return self

    class _FakeProf:
        def step(self):
            prof_steps[0] += 1

        def key_averages(self):
            return r0_events

    @contextlib.contextmanager
    def _fake_profile(**kw):
        yield _FakeProf()

    ft = _make_fake_torch()
    ft.int32 = "int32"
    ft.empty = lambda n, dtype=None, device=None: _FakeL2Buf()
    ft.cuda = SimpleNamespace(synchronize=lambda dev=None: None)
    fake_tp = SimpleNamespace(
        ProfilerActivity=SimpleNamespace(CUDA="CUDA"),
        schedule=lambda **kw: kw,
        profile=_fake_profile,
    )
    ft.profiler = fake_tp
    monkeypatch.setitem(sys.modules, "torch", ft)
    monkeypatch.setitem(sys.modules, "torch.profiler", fake_tp)

    dist2 = _SpyDistOps(world_size=2)
    empty_calls = [0]

    def _counting_empty(n, dtype=None, device=None):
        empty_calls[0] += 1
        return _FakeL2Buf()

    ft.empty = _counting_empty
    ka = _torch_kernel_profiler(
        lambda: step_calls.__setitem__(0, step_calls[0] + 1),
        3,
        flush_l2=True,
        dist_ops=dist2,
        device="cuda:0",
    )
    assert len(ka) == 3 and empty_calls[0] == 1
    assert prof_steps[0] == 2
    assert step_calls[0] == 1 + 2 * 3  # 1 warmup + 2 phases * 3 iters
    assert zero_calls[0] == 2 * 3
    assert dist2.barrier_calls == 1 + 2 * 3  # 1 pre-profile barrier + 2*3 per-iter barriers

    # Passing flush_l2_fn reuses event_factory's buffer without allocating a second 256 MB tensor.
    reused_flushes = [0]
    _torch_kernel_profiler(
        lambda: None,
        2,
        flush_l2=True,
        dist_ops=_SpyDistOps(world_size=1),
        device="cuda:0",
        flush_l2_fn=lambda: reused_flushes.__setitem__(0, reused_flushes[0] + 1),
    )
    assert empty_calls[0] == 1 and reused_flushes[0] == 4


def test_comm_mscclpp_and_nccl_wire_format_and_grid_wiring(monkeypatch):
    # 1. MscclppEPComm QuantConfig + num_blocks + prequantized / throughput FP8 wiring
    created_cfgs: list[Any] = []
    dispatch_calls: list[dict] = []

    class _FakeComm:
        num_blocks = (64, 62)

        def __init__(self, cfg) -> None:
            created_cfgs.append(cfg)

        def is_available(self) -> bool:
            return True

        def initialize(self) -> None:
            pass

        def prepare(self, ids, output_count=None):
            return "prep-handle"

        def get_dispatch_output_buffer(self):
            return "comm-owned-buf"

        def dispatch(self, x, ids, weights, **kwargs):
            dispatch_calls.append({"x": x, "kwargs": kwargs})
            dispatched = SimpleNamespace(
                tokens=x,
                topk_ids=ids,
                weights=weights,
                quant=SimpleNamespace(scale=2.0, block_scales=None),
                combine_input_buffer="comb-buf",
                layout=SimpleNamespace(
                    num_tokens_per_rank=np.array([4], dtype=np.int32),
                    num_tokens_per_expert=np.array([2, 2], dtype=np.int32),
                ),
            )
            return dispatched, "disp-handle"

        def combine(self, buf, handle, out=None):
            pass

    fake_ep = SimpleNamespace(
        MoEMode=SimpleNamespace(LATENCY="LATENCY", THROUGHPUT="THROUGHPUT"),
        DispatchLayout=SimpleNamespace(EXPERT_MAJOR="EM", RANK_MAJOR="RM", TOKEN_MAJOR="TM"),
        CombineMode=SimpleNamespace(RANK_LOCAL_REDUCE="RLR", DIRECT_SEND="DS"),
        DispatchDataType=SimpleNamespace(
            BF16="BF16", FP8_E4M3="FP8_E4M3", FP8_E4M3_STATIC="FP8_E4M3_STATIC", MXFP8_E4M3="MXFP8_E4M3"
        ),
        QuantConfig=type(
            "QuantConfig",
            (),
            {
                "InputMode": SimpleNamespace(QUANTIZE="QUANTIZE", PREQUANTIZED="PREQUANTIZED"),
                "__init__": lambda self, **kw: self.__dict__.update(kw),
            },
        ),
        MoECommunicatorConfig=lambda **kw: SimpleNamespace(**kw),
        MoECommunicator=_FakeComm,
    )
    fake_mscclpp = SimpleNamespace(
        __version__="0.9.0",
        CommGroup=lambda torch_group=None: SimpleNamespace(nranks_per_ipc_domain=1),
        ep=fake_ep,
    )
    fake_dist = SimpleNamespace(distributed_c10d=SimpleNamespace(_get_default_group=lambda: object()))
    ft = _make_fake_torch()
    ft.float8_e4m3fn = "float8_e4m3fn"
    ft.int32 = "int32"
    ft.float32 = "float32"
    ft.empty = lambda *a, **kw: _MockTensor(np.zeros((1,), dtype=np.float32))
    ft.cuda = SimpleNamespace(is_available=lambda: False)
    ft.distributed = fake_dist
    monkeypatch.setitem(sys.modules, "torch", ft)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "mscclpp", fake_mscclpp)
    monkeypatch.setitem(sys.modules, "mscclpp.ep", fake_ep)

    x_t = _MockTensor(np.ones((4, 128), dtype=np.float32))
    ids_t = _MockTensor(np.zeros((4, 2), dtype=np.int64), dtype="int64")
    w_t = _MockTensor(np.ones((4, 2), dtype=np.float32), dtype="float32")

    # Latency rank_major static FP8 + prequantized + combine FP8 + comm_blocks=(64, 62)
    cfg_s = _cfg(
        compute="none",
        layout="rank_major",
        dispatch_dtype="fp8_e4m3_static",
        combine_dtype="fp8_e4m3_static",
        fp8_scale=2.0,
        fp8_input_mode="prequantized",
        comm_blocks=(64, 62),
    )
    mc = MscclppEPComm()
    mc.setup(cfg_s, 0, x_t, ids_t, w_t, None, None, x_t)
    assert created_cfgs[-1].num_blocks == (64, 62)
    assert created_cfgs[-1].quant.format == "FP8_E4M3_STATIC"
    assert created_cfgs[-1].quant.scale == pytest.approx(2.0)
    assert created_cfgs[-1].quant.input_mode == "PREQUANTIZED"
    assert created_cfgs[-1].quant.combine_format == "FP8_E4M3_STATIC"
    assert mc.dispatch_input.dtype == "float8_e4m3fn"
    # refresh_input() must update dispatch_input in-place (CUDA Graph pointer stability)
    orig_disp_buf = mc.dispatch_input
    mc.refresh_input(_MockTensor(np.full((4, 128), 3.0, dtype=np.float32)))
    assert mc.dispatch_input is orig_disp_buf and orig_disp_buf.copy_calls == 1
    assert np.allclose(orig_disp_buf.arr, 6.0)
    assert mc.metadata()["dispatch_dtype"] == "fp8_e4m3_static"
    assert mc.metadata()["combine_dtype"] == "fp8_e4m3_static"
    assert mc.metadata()["comm_blocks"] == (64, 62)
    mc.close()

    # Throughput fp8_e4m3 prepares block_scales in dispatch_quant and updates in-place on refresh_input
    cfg_tp = _cfg(
        compute="none",
        comm_mode="throughput",
        layout="rank_major",
        dispatch_dtype="fp8_e4m3",
        comm_blocks=32,
    )
    mc_tp = MscclppEPComm()
    mc_tp.setup(cfg_tp, 0, x_t, ids_t, w_t, None, None, x_t)
    assert created_cfgs[-1].num_blocks == 32
    assert created_cfgs[-1].quant.format == "FP8_E4M3"
    assert mc_tp.dispatch_input.dtype == "float8_e4m3fn"
    assert mc_tp.dispatch_quant is not None and mc_tp.dispatch_quant.format == "FP8_E4M3"
    orig_tp_buf, orig_tp_scales = mc_tp.dispatch_input, mc_tp.dispatch_quant.block_scales
    mc_tp.refresh_input(_MockTensor(np.full((4, 128), 2.0, dtype=np.float32)))
    assert mc_tp.dispatch_input is orig_tp_buf and mc_tp.dispatch_quant.block_scales is orig_tp_scales
    assert orig_tp_buf.copy_calls == 1 and orig_tp_scales.copy_calls == 1
    mc_tp.close()

    # 2. NcclEPComm latency fp8_e4m3 wiring
    nccl_dispatch_outputs: list[Any] = []

    class _FakeNcclHandle:
        def destroy(self):
            pass

    class _FakeNcclGroup:
        def create_handle(self, *a, **kw):
            return _FakeNcclHandle()

        def destroy(self):
            pass

    fake_nccl_core = SimpleNamespace(
        get_unique_id=lambda: b"uid",
        get_version=lambda: SimpleNamespace(libnccl=SimpleNamespace(version="2.26")),
        Communicator=SimpleNamespace(init=lambda **kw: SimpleNamespace(destroy=lambda: None)),
    )
    fake_nccl_ep = SimpleNamespace(
        Algorithm=SimpleNamespace(LOW_LATENCY="LL", THROUGHPUT="HT"),
        Layout=SimpleNamespace(EXPERT_MAJOR="EM", RANK_MAJOR="RM", FLAT="FLAT"),
        ExpertIdKind=SimpleNamespace(LOCAL="LOCAL"),
        GroupConfig=lambda **kw: SimpleNamespace(**kw),
        AllocConfig=lambda **kw: SimpleNamespace(**kw),
        HandleConfig=lambda **kw: SimpleNamespace(**kw),
        DispatchConfig=lambda **kw: SimpleNamespace(**kw),
        CombineConfig=lambda **kw: SimpleNamespace(**kw),
        Tensor=lambda t: SimpleNamespace(tensor=t),
        LayoutInfo=lambda **kw: SimpleNamespace(**kw),
        DispatchInputs=lambda **kw: SimpleNamespace(**kw),
        DispatchOutputs=lambda **kw: (nccl_dispatch_outputs.append(kw), SimpleNamespace(**kw))[1],
        CombineInputs=lambda **kw: SimpleNamespace(**kw),
        CombineOutputs=lambda **kw: SimpleNamespace(**kw),
        Group=SimpleNamespace(create=lambda comm, cfg: _FakeNcclGroup()),
    )
    ft.cuda = SimpleNamespace(
        current_stream=lambda dev=None: SimpleNamespace(cuda_stream=123),
        synchronize=lambda dev=None: None,
    )
    ft.empty = lambda shape, dtype=None, device=None: SimpleNamespace(shape=shape, dtype=dtype, device=device)
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(core=fake_nccl_core, ep=fake_nccl_ep))
    monkeypatch.setitem(sys.modules, "nccl.core", fake_nccl_core)
    monkeypatch.setitem(sys.modules, "nccl.ep", fake_nccl_ep)

    nc = NcclEPComm()
    # hidden not multiple of 512 raises ValueError
    with pytest.raises(ValueError, match="512"):
        nc.setup(
            _cfg(comm="nccl-ep", compute="none", dispatch_dtype="fp8_e4m3", hidden=128),
            0,
            x_t,
            ids_t,
            w_t,
            None,
            x_t,
            x_t,
        )

    cfg_nc = _cfg(comm="nccl-ep", compute="none", dispatch_dtype="fp8_e4m3", hidden=512)
    nc.setup(cfg_nc, 0, _MockTensor(np.ones((4, 512), dtype=np.float32)), ids_t, w_t, None, x_t, x_t)
    assert nc.recv.dtype == "float8_e4m3fn" and nc.recv.shape == (2, 4, 512)
    assert nc.recv_scales.dtype == "float32" and nc.recv_scales.shape == (2, 4, 4)
    assert nc.last_quant is not None and nc.last_quant.block_scales is nc.recv_scales
    assert "scales" in nccl_dispatch_outputs[-1]
    assert nc.metadata()["dispatch_dtype"] == "fp8_e4m3" and nc.metadata()["combine_dtype"] == "bf16"
    nc.close()


def test_deepep_cli_config_validation_and_factory():
    assert isinstance(_create_comm("deepep"), DeepEPComm)
    assert DeepEPComm().uses_adapted_layout(_cfg(comm="deepep", compute="none")) is True

    parser = build_parser()
    cfg = config_from_args(
        parser.parse_args(
            [
                "--comm",
                "deepep",
                "--comm-mode",
                "latency",
                "--compute",
                "none",
                "--combine-mode",
                "direct_send",
                "--dispatch-dtype",
                "fp8_e4m3_static",
                "--fp8-scale",
                "1.5",
                "--fp8-input-mode",
                "prequantized",
                "--comm-blocks",
                "24",
            ]
        ),
        world_size=8,
        gpus_per_node=8,
    )
    assert cfg.comm == "deepep"
    assert cfg.effective_layout == "rank_major"
    assert cfg.combine_mode == "direct_send"
    assert cfg.comm_blocks == 24

    # Throughput also defaults to rank_major and supports fp8_e4m3 / mxfp8_e4m3
    cfg_tp = _cfg(comm="deepep", comm_mode="throughput", compute="none", dispatch_dtype="mxfp8_e4m3")
    cfg_tp.validate()
    assert cfg_tp.effective_layout == "rank_major"

    # Expert major supports bf16 and fp8_e4m3
    _cfg(comm="deepep", layout="expert_major", compute="none", dispatch_dtype="fp8_e4m3").validate()

    for kwargs, match in (
        ({"comm": "deepep", "layout": "token_major", "compute": "none"}, "does not support layout"),
        ({"comm": "deepep", "comm_blocks": (32, 30), "compute": "none"}, "single integer"),
        (
            {"comm": "deepep", "layout": "expert_major", "compute": "none", "dispatch_dtype": "fp8_e4m3_static"},
            "rank_major",
        ),
        (
            {"comm": "deepep", "layout": "expert_major", "compute": "none", "dispatch_dtype": "mxfp8_e4m3"},
            "rank_major",
        ),
        (
            {
                "comm": "deepep",
                "layout": "rank_major",
                "compute": "none",
                "dispatch_dtype": "fp8_e4m3_static",
                "combine_dtype": "fp8_e4m3_static",
            },
            "mscclpp-ep latency rank_major",
        ),
        (
            {"comm": "deepep", "compute": "none", "dispatch_dtype": "bf16", "fp8_input_mode": "prequantized"},
            "prequantized",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            _cfg(**kwargs).validate()


def test_deepep_comm_mocked_lifecycle_latency_throughput_and_dtypes(monkeypatch):
    # Missing deep_ep raises clean RuntimeError
    monkeypatch.setitem(sys.modules, "deep_ep", None)
    with pytest.raises(RuntimeError, match="optional 'deep_ep'"):
        DeepEPComm().setup(_cfg(comm="deepep", compute="none"), 0, None, None, None, None, None, None)

    buf_inits: list[dict] = []
    disp_calls: list[dict] = []
    comb_calls: list[dict] = []
    lifecycle: list[str] = []

    class _FakeEPBuffer:
        def __init__(self, group, **kw) -> None:
            buf_inits.append({"group": group, **kw})

        def dispatch(self, **kw):
            disp_calls.append(kw)
            x_in = kw["x"]
            if kw.get("do_expand"):
                handle = SimpleNamespace(psum_num_recv_tokens_per_expert=np.array([2, 4], dtype=np.int32))
                w_1d = _MockTensor(np.full((4,), 0.5, dtype=np.float32), dtype="float32")
                return x_in, None, w_1d, handle, None
            handle = SimpleNamespace(
                psum_num_recv_tokens_per_scaleup_rank=[_MockTensor(np.array([3], dtype=np.int32), dtype="int32")]
            )
            return x_in, kw.get("topk_idx"), kw.get("topk_weights"), handle, None

        def combine(self, **kw):
            comb_calls.append(kw)
            return (_MockTensor(np.ones((4, 128), dtype=np.float32)), None)

        def destroy(self):
            lifecycle.append("buffer_destroy")

    fake_deep_ep = SimpleNamespace(
        EPBuffer=_FakeEPBuffer,
        destroy_all_managed_nccl_comm=lambda: lifecycle.append("destroy_nccl_comm"),
    )
    fake_math = SimpleNamespace(
        per_token_cast_to_fp8=lambda x: (
            _MockTensor(x.arr, dtype="float8_e4m3fn"),
            _MockTensor(np.ones((4, 1), dtype=np.float32)),
        )
    )
    fake_dist = SimpleNamespace(
        group=SimpleNamespace(WORLD="world-gloo"),
        is_initialized=lambda: True,
        get_backend=lambda g: "gloo",
        new_group=lambda backend=None: (lifecycle.append(f"new_group:{backend}"), "nccl-group")[1],
        destroy_process_group=lambda g: lifecycle.append(f"destroy_pg:{g}"),
    )
    ft = _make_fake_torch()
    ft.float8_e4m3fn = "float8_e4m3fn"
    ft.bfloat16 = "bfloat16"
    ft.float32 = "float32"
    ft.int32 = "int32"
    ft.uint8 = "uint8"
    ft.empty = lambda shape, dtype=None, device=None: _MockTensor(
        np.zeros(shape, dtype=np.float32), dtype=dtype, device=device
    )
    ft.full = lambda shape, val, dtype=None, device=None: np.full(shape, val, dtype=np.int64)
    ft.zeros = lambda shape, dtype=None, device=None: np.zeros(shape, dtype=np.int64)
    ft.arange = lambda n, device=None: np.arange(n)
    ft.ceil = lambda t: _MockTensor(np.ceil(t.arr), dtype=t.dtype, device=t.device)
    ft.log2 = lambda t: _MockTensor(np.log2(t.arr), dtype=t.dtype, device=t.device)
    ft.ones_like = lambda t, dtype=None: _MockTensor(np.ones_like(t.arr), dtype=dtype or t.dtype, device=t.device)
    ft.ldexp = lambda a, b: _MockTensor(np.ldexp(a.arr, b.arr.astype(np.int32)), dtype="float32", device=a.device)
    ft.cuda = SimpleNamespace(is_available=lambda: False)
    ft.distributed = fake_dist
    monkeypatch.setitem(sys.modules, "torch", ft)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "deep_ep", fake_deep_ep)
    monkeypatch.setitem(sys.modules, "deep_ep.utils", SimpleNamespace(math=fake_math))
    monkeypatch.setitem(sys.modules, "deep_ep.utils.math", fake_math)

    x_t = _MockTensor(np.ones((4, 128), dtype=np.float32))
    ids_t = _MockTensor(np.zeros((4, 2), dtype=np.int64), dtype="int64")
    w_t = _MockTensor(np.ones((4, 2), dtype=np.float32), dtype="float32")

    # 0. EP_DISABLE_GIN=0 with --graph layer fails fast with ValueError
    monkeypatch.setenv("EP_DISABLE_GIN", "0")
    with pytest.raises(ValueError, match="EP_DISABLE_GIN=1"):
        DeepEPComm().setup(_cfg(comm="deepep", compute="none", graph="layer"), 0, x_t, ids_t, w_t, None, None, x_t)
    monkeypatch.delenv("EP_DISABLE_GIN", raising=False)

    # 1. Latency rank_major BF16 + graph=layer (cached dispatch on 2nd call) + comm_blocks=24
    cfg_lat = _cfg(comm="deepep", compute="none", comm_blocks=24, graph="layer")
    dc = DeepEPComm()
    dc.setup(cfg_lat, 0, x_t, ids_t, w_t, None, None, x_t)
    assert dc.combine_applies_weights is False
    assert buf_inits[-1]["group"] == "nccl-group"
    assert buf_inits[-1]["use_fp8_dispatch"] is False
    assert buf_inits[-1]["allow_multiple_reduction"] == 1
    toks1, cnts1 = dc.dispatch()
    assert toks1 is x_t and cnts1 is None and disp_calls[-1]["do_cpu_sync"] is True and disp_calls[-1]["num_sms"] == 24
    assert dc.route_valid_rows.tolist() == [True, True, True, False]
    dc.dispatch()  # 2nd call uses cached handle (graph=layer, EP_DISABLE_GIN=1)
    assert "handle" in disp_calls[-1] and "topk_idx" not in disp_calls[-1]
    out = dc.combine()
    assert out is dc.last_output and comb_calls[-1]["topk_weights"] is w_t and comb_calls[-1]["num_sms"] == 24
    meta = dc.metadata()
    assert (
        meta["communication_backend"] == "deepep" and meta["num_sms"] == 24 and meta["dispatch_layout"] == "rank_major"
    )
    dc.close()
    assert lifecycle == ["new_group:nccl", "buffer_destroy", "destroy_nccl_comm", "destroy_pg:nccl-group"]

    # 2. Throughput rank_major fp8_e4m3_static + refresh_input in-place update
    cfg_st = _cfg(
        comm="deepep", comm_mode="throughput", compute="none", dispatch_dtype="fp8_e4m3_static", fp8_scale=2.0
    )
    dc_st = DeepEPComm()
    dc_st.setup(cfg_st, 0, x_t, ids_t, w_t, None, None, x_t)
    assert buf_inits[-1]["use_fp8_dispatch"] is True
    assert dc_st.dispatch_x.dtype == "float8_e4m3fn"
    orig_st = dc_st.dispatch_x
    dc_st.refresh_input(_MockTensor(np.full((4, 128), 5.0, dtype=np.float32)))
    assert dc_st.dispatch_x is orig_st and orig_st.copy_calls == 1 and np.allclose(orig_st.arr, 10.0)
    dc_st.dispatch()
    assert dc_st.last_quant is not None and dc_st.last_quant.scale == pytest.approx(2.0)
    dc_st.close()

    # 3. Expert-major fp8_e4m3 + combine_mode=direct_send (combine_applies_weights=False) + refresh_input in-place
    cfg_em = _cfg(
        comm="deepep", layout="expert_major", compute="none", dispatch_dtype="fp8_e4m3", combine_mode="direct_send"
    )
    dc_em = DeepEPComm()
    dc_em.setup(cfg_em, 0, x_t, ids_t, w_t, None, None, x_t)
    assert dc_em.combine_applies_weights is False
    assert buf_inits[-1]["allow_multiple_reduction"] == 0
    assert isinstance(dc_em.dispatch_x, tuple) and dc_em.dispatch_x[0].dtype == "float8_e4m3fn"
    orig_em_tok, orig_em_sc = dc_em.dispatch_x
    dc_em.refresh_input(_MockTensor(np.full((4, 128), 3.0, dtype=np.float32)))
    assert dc_em.dispatch_x[0] is orig_em_tok and dc_em.dispatch_x[1] is orig_em_sc
    dc_em.dispatch()
    # Expert-major builds 2D route_ids from psum_num_recv_tokens_per_expert and normalizes 1D weights to [rows, 1]
    assert dc_em.route_ids.shape == (4, 1) and dc_em.route_ids[:, 0].tolist() == [0, 0, 1, 1]
    assert dc_em.route_weights.shape == (4, 1)
    dc_em.combine()
    assert comb_calls[-1]["topk_weights"] is None
    dc_em.close()

    # 3b. Expert-major rank_local_reduce passes raw 1D weights to combine while exposing [rows, 1] route_weights
    cfg_em_rlr = _cfg(comm="deepep", layout="expert_major", compute="none", combine_mode="rank_local_reduce")
    dc_em_rlr = DeepEPComm()
    dc_em_rlr.setup(cfg_em_rlr, 0, x_t, ids_t, w_t, None, None, x_t)
    dc_em_rlr.dispatch()
    assert dc_em_rlr.route_ids.shape == (4, 1) and dc_em_rlr.route_weights.shape == (4, 1)
    dc_em_rlr.combine()
    assert comb_calls[-1]["topk_weights"].shape == (4,)
    dc_em_rlr.close()

    # 4. MXFP8 rank_major (hidden % 128 check + refresh_input in-place)
    cfg_mx = _cfg(comm="deepep", compute="none", dispatch_dtype="mxfp8_e4m3")
    dc_mx = DeepEPComm()
    dc_mx.setup(cfg_mx, 0, x_t, ids_t, w_t, None, None, x_t)
    assert isinstance(dc_mx.dispatch_x, tuple) and dc_mx.dispatch_x[0].dtype == "float8_e4m3fn"
    assert dc_mx.dispatch_x[1].dtype == "int32"
    orig_mx_tok, orig_mx_sf = dc_mx.dispatch_x
    dc_mx.refresh_input(_MockTensor(np.full((4, 128), 2.0, dtype=np.float32)))
    assert dc_mx.dispatch_x[0] is orig_mx_tok and dc_mx.dispatch_x[1] is orig_mx_sf
    dc_mx.dispatch()
    assert dc_mx.last_quant is not None and dc_mx.last_quant.block_scales.dtype == "uint8"
    dc_mx.close()

    with pytest.raises(ValueError, match="128"):
        DeepEPComm().setup(
            _cfg(comm="deepep", compute="none", dispatch_dtype="mxfp8_e4m3", hidden=64),
            0,
            _MockTensor(np.ones((4, 64), dtype=np.float32)),
            ids_t,
            w_t,
            None,
            None,
            x_t,
        )

    # 5. DeepEP rank_major fp8_e4m3 reference uses static fp8_scale (not dynamic 128-element block scales)
    cfg_ref = _cfg(comm="deepep", layout="rank_major", compute="none", dispatch_dtype="fp8_e4m3", fp8_scale=2.0)
    x_big = _MockTensor(np.full((4, 128), 300.0, dtype=np.float32))
    rt = _wire_roundtrip_torch(x_big, cfg_ref)
    # Static scale=2.0 clamps 300*2=600 to 448 -> 448/2 = 224 (dynamic block128 would preserve ~300)
    assert np.allclose(rt.arr, 224.0)


def test_unfused_adapted_identity_fp8_scaling_and_atomic_slot_reorder_check():
    # 1. Adapted --compute identity with non-BF16 dispatch_dtype allocates self.recv cleanly (passes None to comm.setup)
    #    AND scales combine_buffer by fp8_scale when combine_dtype == "fp8_e4m3_static".
    class _Fp8AdaptedComm:
        adapt_layout = True
        combine_applies_weights = False
        route_id_base = 0

        def __init__(self, fp8_scale: float) -> None:
            self.fp8_scale = fp8_scale
            self.received_recv = "unset"
            self.last_quant = None

        def uses_adapted_layout(self, config) -> bool:
            return True

        def setup(self, config, rank, inputs, topk_ids, topk_weights, recv, expert_output, output) -> None:
            self.received_recv = recv
            self.inputs = inputs
            self.route_ids = topk_ids
            self.route_weights = topk_weights
            self.route_valid_rows = np.ones(inputs.shape[0], dtype=bool)
            self.combine_buffer = np.zeros_like(inputs, dtype=np.float32)
            self.output = output

        def dispatch(self):
            self.last_quant = SimpleNamespace(scale=self.fp8_scale, block_scales=None)
            return self.inputs * self.fp8_scale, None

        def combine(self):
            np.copyto(self.output, self.combine_buffer / self.fp8_scale)
            return self.output

        def metadata(self):
            return {"communication_backend": "fp8-adapted"}

        def close(self) -> None:
            pass

    cfg_id = _cfg(
        compute="identity",
        layout="rank_major",
        dispatch_dtype="fp8_e4m3_static",
        combine_dtype="fp8_e4m3_static",
        fp8_scale=2.5,
    )
    comm_id = _Fp8AdaptedComm(fp8_scale=2.5)
    layer_id = UnfusedMoELayer(cfg_id, 0, "cpu", comm=comm_id)
    x = np.full((4, 128), 2.0, dtype=np.float32)
    ids = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.int64)
    w = np.full((4, 2), 0.5, dtype=np.float32)
    layer_id.setup(x, ids, w, local_counts=[4, 4])
    assert layer_id.recv is not None and comm_id.received_recv is None
    # combine_buffer must be scaled by fp8_scale=2.5 (weighted sum=2.0 -> stored=5.0), combine divides by 2.5 -> 2.0
    assert np.allclose(comm_id.combine_buffer, 5.0)
    out_id = layer_id.run_layer(x, ids, w)
    assert np.allclose(out_id, 2.0)

    # 2. --compute none with non-deterministic atomic receive-slot order across dispatches:
    #    --check (initial, changed_input, after_timing) passes via run_verify(), while timed run_layer() stays pure.
    class _AtomicReorderComm:
        adapt_layout = True
        combine_applies_weights = False
        route_id_base = 0
        last_quant = None

        def __init__(self, clock: list[float]) -> None:
            self.clock = clock
            self.perm_idx = 0

        def uses_adapted_layout(self, config) -> bool:
            return True

        def setup(self, config, rank, inputs, topk_ids, topk_weights, recv, expert_output, output) -> None:
            self.inputs = inputs
            self.orig_ids = topk_ids
            self.orig_weights = topk_weights
            self.route_valid_rows = np.ones(inputs.shape[0], dtype=bool)
            self.combine_buffer = np.zeros_like(inputs, dtype=np.float32)
            self.output = output

        def refresh_input(self, inputs) -> None:
            self.inputs = inputs

        def dispatch(self):
            self.clock[0] += 0.010
            # Rotate receive rows on every dispatch (simulating atomic slot assignment)
            shift = self.perm_idx % self.inputs.shape[0]
            self.perm_idx += 1
            self._last_shift = shift
            self.route_ids = np.roll(self.orig_ids, shift, axis=0)
            self.route_weights = np.roll(self.orig_weights, shift, axis=0)
            return np.roll(self.inputs, shift, axis=0), None

        def combine(self):
            self.clock[0] += 0.010
            # Un-roll using the most recent dispatch's atomic slot mapping
            np.copyto(self.output, np.roll(self.combine_buffer, -self._last_shift, axis=0))
            return self.output

        def metadata(self):
            return {"communication_backend": "atomic-reorder"}

        def close(self) -> None:
            pass

    clk = [0.0]
    cfg_none = _cfg(compute="none", layout="rank_major", warmup=1, iterations=4, graph="none", check=True)
    x_distinct = np.arange(4 * 128, dtype=np.float32).reshape(4, 128) * 0.01
    layer_none = UnfusedMoELayer(cfg_none, 0, "cpu", comm=_AtomicReorderComm(clk))
    summary = run_benchmark(
        cfg_none,
        rank=0,
        device="cpu",
        backend=layer_none,
        inputs=x_distinct,
        event_factory=_SpyEventFactory(clk),
        dist_ops=_SpyDistOps(1),
    )
    assert summary["correctness"]["status"] == "passed"
    assert set(summary["correctness"]["checks"]) == {"initial", "changed_input", "after_timing"}
