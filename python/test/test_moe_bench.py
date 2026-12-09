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
from mscclpp_benchmark.moe_bench.backends.megamoe import MegaMoELayer, _MegaMoEAPI, is_megamoe_available
from mscclpp_benchmark.moe_bench.backends.unfused import UnfusedMoELayer
from mscclpp_benchmark.moe_bench.config import ROUTING_PRESETS
from mscclpp_benchmark.moe_bench.reference import CHECK_ATOL, CHECK_RTOL, ROUNDING_SLACK, compare_outputs
from mscclpp_benchmark.moe_bench.results import stability_diagnostics
from mscclpp_benchmark.moe_bench.routing import generate_routing, load_summary, send_counts, traffic_summary
from mscclpp_benchmark.moe_bench.runner import (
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
    assert {"unfused", "megamoe"} <= set(list_backends())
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
        ({"compute": "identity", "autotune": True}, "--compute identity"),
        ({"backend": "megamoe", "weight_dtype": "mxfp8", "activation_dtype": "bf16", "autotune": True}, "W8A16"),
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


def test_megamoe_direct_aot_and_bootstrap_retries(monkeypatch):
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

    ft = _make_fake_torch()
    ft.cuda.is_available = lambda: True
    monkeypatch.setitem(sys.modules, "torch", ft)
    monkeypatch.setattr("mscclpp_benchmark.moe_bench.backends.megamoe.time.sleep", lambda _: None)
    compile_calls, passed_kernels, resolve_calls, attempts = [], [], [], [0]

    class _W4Mismatch(ValueError):
        pass

    def _mm(init_fn, *, resolve_w4=None):
        def _default_resolve(mm_cfg, profile_path=None, device_name=None):
            resolve_calls.append((profile_path, device_name))
            return {"profile": profile_path, "gpu": device_name}

        return _MegaMoEAPI(
            Communicator=lambda boot: SimpleNamespace(),
            TcpBootstrap=SimpleNamespace(create=lambda r, w: SimpleNamespace(initialize=init_fn, barrier=lambda: None)),
            MegaMoE=lambda mm_cfg, comm, *w, kernel=None: (passed_kernels.append(kernel), SimpleNamespace())[1],
            MegaMoEConfig=lambda **kw: SimpleNamespace(
                is_w8a16=(kw["weight_dtype"] == "mxfp8"),
                local_experts=1,
                hidden=kw["hidden"],
                intermediate=kw["intermediate"],
            ),
            quantize_mxfp4=lambda src: (src, src),
            quantize_mxfp8=lambda src: (src, src),
            compile_kernel=lambda kcfg, cache_dir=None: (compile_calls.append(kcfg), "jit-kernel")[1],
            resolve_w4a8_kernel_config=resolve_w4 or _default_resolve,
            W4A8KernelProfileMismatchError=_W4Mismatch,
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
    assert l_aot.metadata()["kernel_selection"] == "builtin_aot" and l_aot.metadata()["autotune"] is False
    l_aot.refresh_input(_FakeTensor((4, 128)))
    assert l_aot.inputs.copy_calls == 0

    # Packaged --w4-profile (empty string) -> packaged_profile; explicit path -> w4_profile.
    l_pkg = MegaMoELayer(_cfg(backend="megamoe", experts_per_rank=1, top_k=1, w4_profile=""), 0, "cpu")
    with mock.patch.object(l_pkg, "_import_megamoe", return_value=_mm(lambda a: None)):
        l_pkg.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))
    assert len(compile_calls) == 1 and passed_kernels[-1] == "jit-kernel"
    assert l_pkg.metadata()["kernel_selection"] == "packaged_profile" and resolve_calls[-1] == (None, "NVIDIA GB300")

    l_exp = MegaMoELayer(_cfg(backend="megamoe", experts_per_rank=1, top_k=1, w4_profile="/tmp/p.json"), 0, "cpu")
    with mock.patch.object(l_exp, "_import_megamoe", return_value=_mm(lambda a: None)):
        l_exp.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))
    assert l_exp.metadata()["kernel_selection"] == "w4_profile" and resolve_calls[-1] == ("/tmp/p.json", "NVIDIA GB300")

    # Broken parent import in find_spec must return False cleanly instead of raising.
    with mock.patch("importlib.util.find_spec", side_effect=ModuleNotFoundError("No module named 'mscclpp'")):
        assert is_megamoe_available() is False

    def _raise_w4(mm_cfg, profile_path=None, device_name=None):
        raise _W4Mismatch("no exact entry")

    # Packaged --w4-profile mismatch without --autotune fails fast mentioning --autotune.
    l_miss = MegaMoELayer(_cfg(backend="megamoe", experts_per_rank=1, top_k=1, w4_profile=""), 0, "cpu")
    with mock.patch.object(l_miss, "_import_megamoe", return_value=_mm(lambda a: None, resolve_w4=_raise_w4)):
        with pytest.raises(RuntimeError, match="--autotune"):
            l_miss.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))

    # Explicit --w4-profile <path> mismatch MUST fail closed even when --autotune is set.
    l_exp_miss = MegaMoELayer(
        _cfg(backend="megamoe", experts_per_rank=1, top_k=1, w4_profile="custom.json", autotune=True), 0, "cpu"
    )
    with mock.patch.object(l_exp_miss, "_import_megamoe", return_value=_mm(lambda a: None, resolve_w4=_raise_w4)):
        with pytest.raises(RuntimeError, match="Explicit --w4-profile"):
            l_exp_miss.setup(_FakeTensor((4, 128)), _FakeTensor((4, 1)), _FakeTensor((4, 1)))

    # --autotune with --volume ragged: high-volume and low-volume ranks resolve identically (no CTA divergence!).
    cfg_rag = _cfg(
        backend="megamoe",
        world_size=4,
        gpus_per_node=4,
        tokens_per_rank=4,
        volume="ragged",
        experts_per_rank=1,
        top_k=1,
        autotune=True,
    )
    l_rag_hi, l_rag_lo = MegaMoELayer(cfg_rag, 0, "cpu"), MegaMoELayer(cfg_rag, 1, "cpu")
    with mock.patch.object(l_rag_hi, "_import_megamoe", return_value=_mm(lambda a: None, resolve_w4=_raise_w4)):
        l_rag_hi.setup(_FakeTensor((5, 128)), _FakeTensor((5, 1)), _FakeTensor((5, 1)), active_tokens=5)
    with mock.patch.object(l_rag_lo, "_import_megamoe", return_value=_mm(lambda a: None, resolve_w4=_raise_w4)):
        l_rag_lo.setup(_FakeTensor((5, 128)), _FakeTensor((5, 1)), _FakeTensor((5, 1)), active_tokens=3)
    assert l_rag_hi.metadata()["kernel_selection"] == "builtin_aot_fallback"
    assert l_rag_lo.metadata()["kernel_selection"] == "builtin_aot_fallback"
    assert l_rag_hi.metadata()["autotune"] is True and passed_kernels[-2:] == [None, None]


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

    clk_r = [0.0]
    c_chk = _cfg(tokens_per_rank=8, warmup=2, iterations=10, check=True, json_output=str(tmp_path / "out.json"))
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
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["schema_version"] == 1
    assert stability_diagnostics([100.0] * 10 + [140.0] * 10)["split_prefix_pass"] is False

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
    assert seen["device"].type == "cuda" and seen["device"].index == 2
    assert seen["ids"].device == seen["device"] and seen["ids"].dtype == "torch.int64"
    assert seen["weights"].device == seen["device"] and seen["weights"].dtype == "torch.float32"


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


def test_flush_l2_validation_and_cli():
    with pytest.raises(ValueError, match="flush_l2 must be a boolean"):
        MoEBenchConfig(flush_l2=1).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="--flush-l2 with --graph layer requires --graph-batch 1"):
        MoEBenchConfig(graph="layer", graph_batch=2, flush_l2=True).validate()
    MoEBenchConfig(graph="layer", graph_batch=1, flush_l2=True).validate()
    MoEBenchConfig(graph="none", graph_batch=10, flush_l2=True).validate()
    MoEBenchConfig(graph="mlp", graph_batch=10, flush_l2=True).validate()

    parser = build_parser()
    assert config_from_args(parser.parse_args([]), world_size=1, gpus_per_node=1).flush_l2 is False
    cfg_on = config_from_args(
        parser.parse_args(["--flush-l2", "--graph", "layer", "--graph-batch", "1"]), world_size=1, gpus_per_node=1
    )
    assert cfg_on.flush_l2 is True
    cfg_off = config_from_args(parser.parse_args(["--no-flush-l2"]), world_size=1, gpus_per_node=1)
    assert cfg_off.flush_l2 is False


@pytest.mark.parametrize("graph_mode", ["layer", "none"])
def test_flush_l2_runs_strictly_before_start_event(graph_mode):
    trace: list[str] = []
    clock = [0.0]

    class _TracingEvent(_FakeEvent):
        def __init__(self, idx: int) -> None:
            super().__init__(clock)
            self._idx = idx

        def record(self, stream=None) -> None:
            trace.append(f"ev{self._idx}")
            super().record(stream)

    class _TracingFactory(_SpyEventFactory):
        def __init__(self) -> None:
            super().__init__(clock)
            self.flush_calls = 0
            self._next_idx = 0

        def make_event(self) -> _TracingEvent:
            ev = _TracingEvent(self._next_idx)
            self._next_idx += 1
            return ev

        def flush_l2(self) -> None:
            self.flush_calls += 1
            trace.append("flush")
            # Advancing clock during flush must not leak into timed [ev0, ev1] latency.
            clock[0] += 0.250

    for flush_enabled in (False, True):
        trace.clear()
        clock[0] = 0.0
        cfg = _cfg(graph=graph_mode, graph_batch=1, warmup=2, iterations=4, flush_l2=flush_enabled)
        inputs = np.ones((4, 128), dtype=np.float32)
        ids = np.zeros((4, 2), dtype=np.int64)
        weights = np.full((4, 2), 0.5, dtype=np.float32)
        layer = _MockLayer(cfg, 0, None, clock=clock)
        layer.setup(inputs, ids, weights)
        has_graph = layer.capture_graph(cfg.graph, cfg.effective_graph_batch)
        ef = _TracingFactory()
        totals_us, _, _ = execute_timed_loop(
            layer, inputs, ids, weights, cfg, event_factory=ef, dist_ops=_SpyDistOps(), has_layer_graph=has_graph
        )
        expected_flushes = cfg.iterations if flush_enabled else 0
        assert ef.flush_calls == expected_flushes
        expected_us = 40.0 if has_graph else 50.0
        assert totals_us == pytest.approx([expected_us] * cfg.iterations)
        if flush_enabled:
            ev_stride = 2 if has_graph else 4
            assert trace.count("flush") == cfg.iterations
            for i in range(cfg.iterations):
                pos = i * (ev_stride + 1)
                assert trace[pos] == "flush"
                assert trace[pos + 1] == f"ev{i * ev_stride}"

    # Verify metadata records flush_l2 accurately through run_benchmark (with CPU mock factory without flush_l2).
    meta_clock = [0.0]
    cfg_meta = _cfg(graph="layer", graph_batch=1, warmup=1, iterations=2, flush_l2=True)
    summary = run_benchmark(
        cfg_meta,
        rank=0,
        backend=_MockLayer(cfg_meta, 0, None, clock=meta_clock),
        inputs=np.ones((4, 128), dtype=np.float32),
        event_factory=_SpyEventFactory(meta_clock),
        dist_ops=_SpyDistOps(),
    )
    assert summary["metadata"]["timing_methodology"]["flush_l2"] is True
    assert summary["config"]["flush_l2"] is True


def test_pr994_followup_flashinfer_autotune_write_json_sync_and_cuda_device_ctx(tmp_path, monkeypatch):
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
