# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Pure-Python CPU contract tests for mscclpp_benchmark.moe_bench (no GPU, torch, or mocks)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from mscclpp_benchmark.moe_bench import (
    MoEBenchConfig,
    build_parser,
    config_from_args,
    create_layer_backend,
    list_backends,
)
from mscclpp_benchmark.moe_bench.backends.unfused import simulated_gemm_output
from mscclpp_benchmark.moe_bench.config import ROUTING_PRESETS, parse_comm_blocks
from mscclpp_benchmark.moe_bench.reference import (
    CHECK_ATOL,
    CHECK_RTOL,
    ROUNDING_SLACK,
    compare_outputs,
    unfused_reference_output,
)
from mscclpp_benchmark.moe_bench.results import (
    SCHEMA_VERSION,
    extract_kernel_profile,
    format_summary,
    latency_stats,
    stability_diagnostics,
    summarize_kernel_profile,
    summarize_run,
    write_json,
)
from mscclpp_benchmark.moe_bench.routing import generate_routing, load_summary, send_counts, traffic_summary
from mscclpp_benchmark.moe_bench.runner import detect_distributed_env, resolve_rendezvous


def _cfg(**kw) -> MoEBenchConfig:
    return MoEBenchConfig(
        **{**dict(tokens_per_rank=4, hidden=128, intermediate=128, experts_per_rank=2, top_k=2, graph="none"), **kw}
    )


def test_registry_cli_defaults_and_comm_blocks():
    assert {"unfused", "megamoe"} <= set(list_backends())
    with pytest.raises(ValueError, match="Unknown MoE backend"):
        create_layer_backend("missing", _cfg(), 0, None)

    assert parse_comm_blocks(None) is None and parse_comm_blocks("32") == 32 and parse_comm_blocks("64, 62") == (64, 62)
    for bad in ("", "0", "-4", "1,2,3", "8,0", "abc", 0, (0, 2), True):
        with pytest.raises(ValueError, match="comm-blocks"):
            parse_comm_blocks(bad)

    p = build_parser()
    base = config_from_args(p.parse_args([]), world_size=8, gpus_per_node=8)
    assert (base.experts_per_rank, base.num_experts, base.top_k, base.combine_mode) == (16, 128, 8, "rank_local_reduce")

    argv = (
        "--num-experts 64 --comm mscclpp-ep --layout rank_major --compute none --dispatch-dtype fp8_e4m3_static "
        "--combine-dtype fp8_e4m3_static --combine-inter-domain-dtype bf16 --fp8-scale 2.5 --fp8-input-mode prequantized "
        "--comm-blocks 64,62 --qps-per-peer 2 --n-tokens-per-chunk 16 --routing lognormal --expert-placement balanced "
        "--placement-noise 0.2 --graph layer --graph-batch 1 --profile-kernels --flush-l2"
    ).split()
    cfg = config_from_args(p.parse_args(argv), world_size=8, gpus_per_node=8)
    assert (cfg.experts_per_rank, cfg.compute, cfg.dispatch_dtype, cfg.combine_dtype, cfg.comm_blocks) == (
        8,
        "none",
        "fp8_e4m3_static",
        "fp8_e4m3_static",
        (64, 62),
    )
    assert (cfg.combine_inter_domain_dtype, cfg.qps_per_peer, cfg.n_tokens_per_chunk) == ("bf16", 2, 16)
    assert cfg.fp8_scale == pytest.approx(2.5) and cfg.expert_placement == "balanced"
    assert cfg.profile_kernels is True and cfg.flush_l2 is True

    dp = config_from_args(
        p.parse_args("--comm deepep --compute none --comm-blocks 24".split()), world_size=8, gpus_per_node=8
    )
    assert dp.effective_layout == "rank_major" and dp.comm_blocks == 24

    mm = config_from_args(
        p.parse_args(
            "--backend megamoe --weight-dtype mxfp4 --activation-dtype mxfp8 --input-mode direct "
            "--sm-margin 0 --moe-profile --moe-profile-out out/moe.json --trace-out out/trace.json.gz "
            "--autotune --bootstrap-retries 2".split()
        ),
        world_size=8,
        gpus_per_node=8,
    )
    assert (mm.backend, mm.weight_dtype, mm.activation_dtype, mm.input_mode, mm.sm_margin, mm.moe_profile) == (
        "megamoe",
        "mxfp4",
        "mxfp8",
        "direct",
        0,
        "",
    )
    assert (
        mm.autotune is True
        and mm.bootstrap_retries == 2
        and mm.moe_profile_out == "out/moe.json"
        and mm.trace_out == "out/trace.json.gz"
    )
    mm_alias = config_from_args(
        p.parse_args("--backend megamoe --w4-profile p.json --w4-profile-out o.json --autotune".split()),
        world_size=8,
        gpus_per_node=8,
    )
    assert mm_alias.moe_profile == "p.json" and mm_alias.moe_profile_out == "o.json"


def test_config_validation_errors():
    w4 = {"world_size": 4, "gpus_per_node": 4}
    cases = [
        ({**w4, "layout": "rank_major", "combine_mode": "direct_send"}, "direct_send"),
        ({**w4, "comm": "nccl-ep", "combine_mode": "direct_send"}, "direct_send"),
        ({**w4, "comm": "nccl-ep", "comm_mode": "throughput", "graph": "layer"}, "nccl-ep"),
        (
            {
                **w4,
                "comm": "nccl-ep",
                "comm_mode": "throughput",
                "tokens_per_rank": 4,
                "volume": "ragged",
                "graph": "none",
            },
            "even capacity_tokens",
        ),
        ({"graph": "layer", "graph_batch": 2, "flush_l2": True}, "--graph-batch 1"),
        ({"comm": "deepep", "compute": "identity", "graph": "mlp"}, "--graph mlp"),
        (
            {
                "comm": "mscclpp-ep",
                "layout": "expert_major",
                "compute": "identity",
                "dispatch_dtype": "fp8_e4m3",
                "graph": "mlp",
            },
            "--graph mlp",
        ),
        ({"compute": "identity", "autotune": True}, "--compute identity"),
        ({"compute": "none", "autotune": True}, "--compute none"),
        ({"compute": "flashinfer", "dispatch_dtype": "fp8_e4m3"}, "flashinfer"),
        ({"compute": "none", "comm": "nccl-ep", "comm_blocks": 32}, "--comm-blocks"),
        ({"compute": "none", "comm": "deepep", "comm_blocks": (32, 30)}, "single integer"),
        ({"compute": "none", "comm": "deepep", "layout": "token_major"}, "does not support layout"),
        (
            {"compute": "none", "comm": "deepep", "layout": "expert_major", "dispatch_dtype": "fp8_e4m3_static"},
            "rank_major",
        ),
        (
            {"compute": "none", "comm": "mscclpp-ep", "layout": "expert_major", "dispatch_dtype": "mxfp8_e4m3"},
            "rank_major",
        ),
        (
            {
                "compute": "none",
                "comm": "nccl-ep",
                "comm_mode": "throughput",
                "graph": "none",
                "dispatch_dtype": "fp8_e4m3",
            },
            "nccl-ep",
        ),
        (
            {"compute": "none", "layout": "rank_major", "combine_dtype": "fp8_e4m3_static"},
            "fp8_e4m3 or fp8_e4m3_static",
        ),
        ({"fp8_scale": 0.0}, "fp8_scale"),
        ({"fp8_scale": float("nan")}, "fp8_scale"),
        ({"qps_per_peer": 0}, "qps_per_peer"),
        ({"comm": "mscclpp-ep", "qps_per_peer": 5}, "qps-per-peer"),
        ({"comm": "deepep", "compute": "none", "qps_per_peer": 2}, "qps-per-peer"),
        ({"n_tokens_per_chunk": 129}, "n_tokens_per_chunk"),
        ({"comm": "nccl-ep", "compute": "none", "n_tokens_per_chunk": 16}, "n-tokens-per-chunk"),
        ({"combine_inter_domain_dtype": "fp16"}, "combine_inter_domain_dtype"),
        (
            {"comm": "mscclpp-ep", "layout": "expert_major", "compute": "none", "combine_inter_domain_dtype": "bf16"},
            "combine-inter-domain-dtype",
        ),
        ({"routing": "lognormal", "expert_placement": "invalid"}, "expert_placement"),
        ({"routing": "lognormal", "placement_noise": -0.1}, "placement_noise"),
        ({"routing": "balanced", "expert_placement": "balanced"}, "expert_placement='balanced'"),
        ({"routing": "balanced", "expert_placement": "replicated"}, "expert_placement='replicated'"),
        (
            {"routing": "lognormal", "expert_placement": "replicated", "experts_per_rank": 1, "top_k": 1},
            "experts_per_rank >= 2",
        ),
        ({"replica_fraction": 0.0}, "replica_fraction"),
        ({"replica_fraction": 1.5}, "replica_fraction"),
        ({"swiglu_bf16_round": True}, "only for --backend megamoe"),
        (
            {"backend": "megamoe", "activation_dtype": "fp8_static", "mxfp8_quant_fast_math": True},
            "activation-dtype mxfp8",
        ),
        ({"backend": "megamoe", "graph": "mlp"}, "megamoe"),
        ({"backend": "megamoe", "combine_mode": "direct_send"}, "direct_send"),
        ({"backend": "megamoe", "input_mode": "invalid"}, "input_mode"),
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
        ({"backend": "unfused", "trace_out": "trace.json.gz"}, "--backend megamoe"),
        ({"backend": "unfused", "autotune": True, "moe_profile_out": "out.json"}, "--backend megamoe"),
        ({"backend": "megamoe", "autotune": False, "moe_profile_out": "out.json"}, "requires --autotune"),
        (
            {"backend": "megamoe", "autotune": True, "gate_up_clamp": 7.0, "moe_profile_out": "out.json"},
            "unclamped",
        ),
        ({"rtol": -1e-4}, "rtol"),
        ({"atol": float("-inf")}, "atol"),
    ]
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            MoEBenchConfig(**kwargs).validate()
    MoEBenchConfig(rtol=0.0, atol=0.0).validate()
    MoEBenchConfig(
        backend="megamoe", weight_dtype="mxfp4", activation_dtype="fp8_static", activation_scale=0.5
    ).validate()
    MoEBenchConfig(
        backend="megamoe", weight_dtype="mxfp8", activation_dtype="bf16", autotune=True, moe_profile_out="out.json"
    ).validate()


@pytest.mark.parametrize("preset", ROUTING_PRESETS)
def test_routing_presets_and_traffic_invariants(preset):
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


def test_ragged_volume_and_orthogonal_expert_placement():
    base = dict(
        world_size=8, gpus_per_node=4, tokens_per_rank=32, experts_per_rank=4, top_k=4, routing="zipf_skewed", seed=77
    )
    p0, p1 = generate_routing(MoEBenchConfig(**base, volume="ragged", frame=0), 0), generate_routing(
        MoEBenchConfig(**base, volume="ragged", frame=1), 0
    )
    assert (
        sum(p0.active_tokens_per_rank) == 256
        and p0.capacity_tokens == 40
        and p0.active_tokens_per_rank != p1.active_tokens_per_rank
    )
    assert (p0.padded_ids()[p0.active_tokens :] == -1).all() and (p0.padded_weights()[p0.active_tokens :] == 0.0).all()

    def _load(cfg: MoEBenchConfig):
        counts = np.zeros(cfg.num_experts, dtype=np.int64)
        for r in range(cfg.world_size):
            pl = generate_routing(cfg, r)
            assert (np.diff(np.sort(pl.topk_ids, axis=1), axis=1) > 0).all()
            counts += np.bincount(pl.topk_ids.ravel(), minlength=cfg.num_experts)
        return load_summary(counts.tolist(), cfg.world_size)

    ln = dict(
        world_size=16,
        gpus_per_node=8,
        tokens_per_rank=128,
        experts_per_rank=8,
        top_k=8,
        routing="lognormal",
        lognormal_sigma=1.2,
        seed=42,
    )
    ld_def = _load(MoEBenchConfig(**ln, expert_placement="default"))
    ld_b0 = _load(MoEBenchConfig(**ln, expert_placement="balanced", placement_noise=0.0))
    ld_b15 = _load(MoEBenchConfig(**ln, expert_placement="balanced", placement_noise=0.15))
    ld_b50 = _load(MoEBenchConfig(**ln, expert_placement="balanced", placement_noise=0.5))
    assert (
        ld_b15["rank_max_over_mean"] < ld_def["rank_max_over_mean"]
        and ld_b0["rank_max_over_mean"] <= ld_b50["rank_max_over_mean"]
    )
    assert (
        sorted(ld_def["assignments_per_expert"])
        == sorted(ld_b0["assignments_per_expert"])
        == sorted(ld_b15["assignments_per_expert"])
        == sorted(ld_b50["assignments_per_expert"])
    )


@pytest.mark.parametrize("replica_fraction,max_replicas", [(0.25, 8), (0.5, 16), (1.0, 32)])
def test_replicated_placement_shares_hot_experts(replica_fraction, max_replicas):
    def slot_loads(**kw):
        cfg = MoEBenchConfig(
            world_size=32, gpus_per_node=4, tokens_per_rank=128, top_k=7, routing="lognormal", lognormal_sigma=1.3, **kw
        )
        ids = np.concatenate([generate_routing(cfg, r).topk_ids for r in range(cfg.world_size)])
        assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        return np.bincount(ids.ravel(), minlength=cfg.num_experts).reshape(cfg.world_size, cfg.experts_per_rank)

    balanced = slot_loads(experts_per_rank=8, expert_placement="balanced", placement_noise=0.0)
    replicated = slot_loads(
        experts_per_rank=9, expert_placement="replicated", placement_noise=0.0, replica_fraction=replica_fraction
    )
    assert replicated.sum() == balanced.sum()
    # The last slot holds the replicas. The first eight keep every logical expert's home.
    assert 0 < np.count_nonzero(replicated[:, 8]) <= max_replicas
    assert replicated.sum(axis=1).max() < balanced.sum(axis=1).max()
    assert np.count_nonzero(replicated[:, :8]) >= np.count_nonzero(balanced) - max_replicas


def test_reference_compare_and_simulated_gemm_output():
    zeros = np.zeros((4, 8), dtype=np.float32)
    stats, first = compare_outputs(zeros, zeros, rtol=0.0, atol=0.0)
    assert first is None and stats["mismatched_elements"] == 0 and "NaN" not in json.dumps(stats, allow_nan=False)

    bad = zeros.copy()
    bad[1, 2] = 0.25
    assert compare_outputs(bad, zeros, rtol=0.0, atol=0.0)[1]["index"] == [1, 2]

    nan_arr = zeros.copy()
    nan_arr[0, 0] = np.nan
    s_nan, f_nan = compare_outputs(nan_arr, zeros, rtol=CHECK_RTOL, atol=CHECK_ATOL)
    assert s_nan["non_finite_elements"] == 1 and s_nan["relative_l2"] is None and f_nan["actual"] is None

    act, mag = np.full((2, 4), 0.10, dtype=np.float32), np.full((2, 4), 10.0, dtype=np.float32)
    assert (
        compare_outputs(act, np.zeros((2, 4), dtype=np.float32), 0.05, 0.01, magnitude=mag)[0]["mismatched_elements"]
        == 0
    )
    assert ROUNDING_SLACK == 2.0**-6

    x = np.random.default_rng(7).standard_normal((4, 128)).astype(np.float32)
    ids = np.array([[0, 1], [1, 0], [0, -1], [1, 0]], dtype=np.int64)
    w = np.array([[0.3, 0.7], [0.6, 0.4], [0.5, 0.5], [0.8, 0.2]], dtype=np.float32)
    exp, exp_mag = unfused_reference_output(_cfg(compute="none"), x, ids, w)
    assert np.allclose(exp[2], x[2] * 0.5) and np.allclose(exp_mag[0], np.abs(x[0]))

    assert simulated_gemm_output(x, dispatch_dtype="bf16") is x
    assert np.allclose(simulated_gemm_output(x * 2.5, dispatch_dtype="fp8_e4m3_static", fp8_scale=2.5), x, atol=1e-5)
    q_pair = SimpleNamespace(scale=(2.5, 4.0), block_scales=None)
    assert np.allclose(simulated_gemm_output(x * 2.5, dispatch_dtype="fp8_e4m3_static", quant=q_pair), x, atol=1e-5)
    q_b128 = SimpleNamespace(scale=None, block_scales=np.full((4, 1), 0.25, dtype=np.float32))
    assert np.allclose(simulated_gemm_output(x / 0.25, dispatch_dtype="fp8_e4m3", quant=q_b128), x, atol=1e-5)
    q_mx = SimpleNamespace(scale=None, block_scales=np.full((4, 4), 128, dtype=np.uint8))
    assert np.allclose(simulated_gemm_output(x / 2.0, dispatch_dtype="mxfp8_e4m3", quant=q_mx), x, atol=1e-5)


def test_results_kernel_profile_json_and_env(tmp_path, monkeypatch):
    assert latency_stats([10.0, 20.0, 30.0])["median_us"] == pytest.approx(20.0)
    assert stability_diagnostics([100.0] * 10 + [140.0] * 10)["split_prefix_pass"] is False
    assert stability_diagnostics([100.0] * 20)["split_prefix_pass"] is True

    def _ev(key, us):
        return SimpleNamespace(key=key, count=10, self_device_time_total=us)

    kp0 = extract_kernel_profile(
        [
            _ev("dispatchKernel<DispatchLayout::RANK_MAJOR>", 120.0),
            _ev("combineKernel<DispatchLayout::RANK_MAJOR>", 80.0),
        ]
    )
    kp1 = extract_kernel_profile(
        [
            _ev("dispatchKernel<DispatchLayout::RANK_MAJOR>", 160.0),
            _ev("combineKernel<DispatchLayout::RANK_MAJOR>", 100.0),
        ]
    )
    agg = summarize_kernel_profile([kp0, kp1], profile_iterations=10, flush_l2=True)
    assert [agg["dispatch"][k] for k in ("avg_us", "min_us", "max_us")] == pytest.approx([14.0, 12.0, 16.0])
    assert [agg["combine"][k] for k in ("avg_us", "min_us", "max_us")] == pytest.approx([9.0, 8.0, 10.0])

    cfg = _cfg(world_size=2, gpus_per_node=2, compute="none", profile_kernels=True, flush_l2=True)
    summary = summarize_run(
        config_dict=cfg.to_dict(),
        per_rank_totals_us=[[20.0, 22.0, 21.0, 20.0], [25.0, 24.0, 26.0, 25.0]],
        per_rank_phases_us=[[{"dispatch_us": 12.0, "combine_us": 8.0, "total_us": 20.0}] * 4] * 2,
        active_tokens_per_rank=[4, 4],
        traffic=traffic_summary([[4, 4], [4, 4]], [[2, 2], [2, 2]], 2),
        expert_load=load_summary([4, 4, 4, 4], 2),
        metadata={"layer_backend": "unfused"},
        kernel_profile=agg,
    )
    loaded = json.loads(write_json(tmp_path / "summary.json", summary).read_text(encoding="utf-8"))
    assert loaded["schema_version"] == SCHEMA_VERSION and set(loaded["latency"]["phases"]) == {"dispatch", "combine"}
    assert "Kernel profile (Kineto, 10 iters, flush_l2=True):" in format_summary(summary)

    for k in ("RANK", "WORLD_SIZE", "OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE", "SLURM_PROCID", "PMI_RANK"):
        monkeypatch.delenv(k, raising=False)
    assert detect_distributed_env() == (0, 1, 0, 1)
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "8")
    assert detect_distributed_env()[:2] == (3, 8)
    with pytest.raises(RuntimeError, match="MASTER_ADDR"):
        resolve_rendezvous(16, 8, {})
    assert resolve_rendezvous(1, 1, {}) == ("127.0.0.1", "29500")


def test_megamoe_autotune_candidates_search_and_resolution(tmp_path):
    from dataclasses import asdict, dataclass, replace
    from mscclpp_benchmark.moe_bench.backends.megamoe import MegaMoELayer
    from mscclpp_benchmark.moe_bench.backends.megamoe_autotune import (
        DEFAULT_SM100_OPTIN_SHARED_BYTES,
        estimate_w4a8_shared_bytes,
        format_kernel_label,
        run_staged_search,
        stage1_skeleton_candidates,
        stage2_scheduler_candidates,
        stage3_cache_candidates,
    )

    @dataclass(frozen=True)
    class _StubW4Config:
        tile_n: int = 128
        tile_k: int = 128
        load_stages: int = 8
        num_warps: int = 16
        transfer_registers: int = 128
        load_warps: int = 2
        epilogue_tokens: int = 32
        epilogue_warps: int = 4
        epilogue_registers: int = 224
        dispatch_chunk: int = 4096
        dispatch_warps: int = 4
        dispatch_stages: int = 1
        fixed_token_count: bool = False
        expert_major_tasks: bool = False
        cache_weights: bool = False
        cluster_size: int = 2
        adaptive_cache_weights: bool = False
        balanced_token_tiles: bool = False
        balanced_token_alignment: int = 32
        offload_output_store: bool = False
        spread_cluster_scheduling: bool = False
        bulk_reduce_combine: bool = False
        dynamic_scheduling: bool = False
        activation_stages: int = 0

    assert estimate_w4a8_shared_bytes(_StubW4Config(tile_n=192, load_stages=6, dispatch_chunk=4096)) == 207872
    assert estimate_w4a8_shared_bytes(_StubW4Config(tile_n=192, load_stages=7, dispatch_chunk=2560)) == 232448
    assert (
        estimate_w4a8_shared_bytes(_StubW4Config(tile_n=256, load_stages=6, dispatch_chunk=2048, dispatch_stages=2))
        == 227328
    )
    split = _StubW4Config(tile_n=208, load_stages=7, dispatch_chunk=2048, activation_stages=6)
    assert estimate_w4a8_shared_bytes(split) == 223232
    assert estimate_w4a8_shared_bytes(replace(split, activation_stages=0)) > DEFAULT_SM100_OPTIN_SHARED_BYTES

    for hidden in (4096, 5120, 8192, 9216):
        s1 = stage1_skeleton_candidates(_StubW4Config, hidden, fixed_token_count=True)
        assert {c.tile_n for c in s1} == {128, 192, 208, 256}
        assert all(estimate_w4a8_shared_bytes(c) <= DEFAULT_SM100_OPTIN_SHARED_BYTES for c in s1)
        assert any(c.tile_n == 192 and c.load_stages == 7 for c in s1)
        assert any(c.tile_n == 256 and c.load_stages == 6 and c.dispatch_stages == 2 for c in s1)
        assert any((c.tile_n, c.load_stages, c.activation_stages) == (208, 7, 6) for c in s1)
        assert all(c.activation_stages == 0 or c.activation_stages < c.load_stages for c in s1)
        assert len({format_kernel_label(c) for c in s1}) == len(s1)
    assert any(
        c.tile_n == 192 and c.load_stages == 7 and c.dispatch_chunk == 2560
        for c in stage1_skeleton_candidates(_StubW4Config, 5120, fixed_token_count=True)
    )

    s2_dw4 = stage2_scheduler_candidates(_StubW4Config(tile_n=192, load_stages=7, dispatch_chunk=2560))
    assert len(s2_dw4) == 23
    assert {c.balanced_token_alignment for c in s2_dw4 if c.balanced_token_tiles} == {16, 32}
    assert {c.dynamic_scheduling for c in s2_dw4} == {False, True}
    s2_dw2 = stage2_scheduler_candidates(_StubW4Config(tile_n=128, load_stages=8, dispatch_warps=2, dispatch_stages=2))
    assert len(s2_dw2) == 11 and all(not c.offload_output_store for c in s2_dw2)
    assert {c.dynamic_scheduling for c in s2_dw2} == {False, True}
    s2_wide = stage2_scheduler_candidates(_StubW4Config(tile_n=256, balanced_token_alignment=16))
    assert len(s2_wide) == 15
    assert {c.balanced_token_alignment for c in s2_wide if c.balanced_token_tiles} == {16}
    assert {c.dynamic_scheduling for c in s2_wide} == {False, True}
    runner_ups = [replace(split, dispatch_chunk=4096), _StubW4Config(tile_n=256, load_stages=6)]
    s2_multi = stage2_scheduler_candidates(_StubW4Config(tile_n=192, load_stages=7), runner_ups=runner_ups)
    assert {(c.tile_n, c.load_stages, c.activation_stages) for c in s2_multi} == {(192, 7, 0), (208, 7, 6), (256, 6, 0)}
    s3 = stage3_cache_candidates(_StubW4Config(tile_n=256, load_stages=6, dispatch_chunk=2048, dispatch_stages=2))
    assert len(s3) == 5 and all(not c.bulk_reduce_combine for c in s3)
    assert all(not (c.cache_weights and c.adaptive_cache_weights) for c in s3)

    # Simulate N192 winning stage 1 narrowly, then runner-up N256 + (bal, off, spr, dyn) winning stage 2,
    # and Adaptive Retention winning stage 3 (while one candidate hits a runtime error).
    def _eval_batch(stage, batch):
        out = []
        for cfg in batch:
            if cfg.tile_n == 128 and cfg.tile_k == 256:
                out.append(
                    {
                        "_config": cfg,
                        "stage": stage,
                        "label": format_kernel_label(cfg),
                        "config": asdict(cfg),
                        "status": "runtime_error",
                        "median_us": None,
                        "p95_us": None,
                        "cta_count": None,
                        "shared_bytes": estimate_w4a8_shared_bytes(cfg),
                        "error": "simulated failure",
                    }
                )
                continue
            lat = 100.0 if cfg.tile_n == 192 else (103.0 if cfg.tile_n == 256 else 115.0)
            if (
                cfg.tile_n == 256
                and cfg.balanced_token_tiles
                and cfg.offload_output_store
                and cfg.spread_cluster_scheduling
                and cfg.dynamic_scheduling
            ):
                lat = 88.0
            elif cfg.balanced_token_tiles:
                lat -= 2.0
            if cfg.adaptive_cache_weights and not cfg.expert_major_tasks:
                lat -= 3.0
            out.append(
                {
                    "_config": cfg,
                    "stage": stage,
                    "label": format_kernel_label(cfg),
                    "config": asdict(cfg),
                    "status": "ok",
                    "median_us": lat,
                    "p95_us": lat + 1.0,
                    "cta_count": 152,
                    "shared_bytes": estimate_w4a8_shared_bytes(cfg),
                    "error": None,
                }
            )
        return out

    best, records = run_staged_search(
        config_cls=_StubW4Config, hidden=5120, fixed_token_count=True, evaluate_batch=_eval_batch
    )
    assert (
        best.tile_n,
        best.balanced_token_tiles,
        best.offload_output_store,
        best.spread_cluster_scheduling,
        best.dynamic_scheduling,
    ) == (
        256,
        True,
        True,
        True,
        True,
    )
    assert (
        best.adaptive_cache_weights is True and best.expert_major_tasks is False and best.bulk_reduce_combine is False
    )
    assert best.balanced_token_alignment == 16
    assert records[0]["median_us"] == pytest.approx(85.0)
    assert any(r["status"] == "runtime_error" for r in records)

    # Verify MegaMoELayer._resolve_kernel triggers online autotune on miss when autotune=True.
    class _Mismatch(Exception):
        pass

    def _always_miss(*args, **kwargs):
        raise _Mismatch("no exact entry")

    mm_stub = SimpleNamespace(
        resolve_moe_kernel_config=_always_miss,
        compile_kernel=lambda kcfg, cache_dir=None: SimpleNamespace(config=kcfg),
        MoEKernelProfileMismatchError=_Mismatch,
    )
    cfg_auto = _cfg(backend="megamoe", autotune=True, moe_profile="nonexistent.json")
    layer = MegaMoELayer(cfg_auto, 0, None)
    layer.mm_config = SimpleNamespace(is_w8a16=False)
    assert layer._resolve_kernel(mm_stub, "NVIDIA GB200") == (None, "needs_autotune")

    layer_strict = MegaMoELayer(_cfg(backend="megamoe", autotune=False, moe_profile="missing.json"), 0, None)
    layer_strict.mm_config = SimpleNamespace(is_w8a16=False)
    with pytest.raises(RuntimeError, match="Explicit --moe-profile"):
        layer_strict._resolve_kernel(mm_stub, "NVIDIA GB200")

    # Verify terminal formatting renders autotune top-5 summary and saved path.
    summary = summarize_run(
        config_dict=_cfg(backend="megamoe", world_size=2, gpus_per_node=2, autotune=True).to_dict(),
        per_rank_totals_us=[[85.0, 86.0, 84.0, 85.0], [87.0, 86.0, 88.0, 87.0]],
        per_rank_phases_us=[None, None],
        active_tokens_per_rank=[4, 4],
        traffic=traffic_summary([[4, 4], [4, 4]], [[2, 2], [2, 2]], 2),
        expert_load=load_summary([4, 4, 4, 4], 2),
        metadata={
            "layer_backend": "megamoe",
            "kernel_selection": "autotuned",
            "autotune_results": records,
            "moe_profile_out": str(tmp_path / "profiles.json"),
        },
    )
    text = format_summary(summary)
    assert "MegaMoE autotune (" in text and "Saved MegaMoE profile:" in text


def test_megamoe_w8a16_autotune_candidates_and_search():
    from dataclasses import asdict, dataclass
    from mscclpp_benchmark.moe_bench.backends.megamoe import MegaMoELayer
    from mscclpp_benchmark.moe_bench.backends.megamoe_autotune import (
        DEFAULT_SM100_OPTIN_SHARED_BYTES,
        estimate_w8a16_shared_bytes,
        format_kernel_label,
        run_staged_search,
        stage1_w8a16_skeleton_candidates,
        stage2_scheduler_candidates,
        stage3_cache_candidates,
    )

    @dataclass(frozen=True)
    class _StubW8Config:
        tile_n: int = 128
        load_stages: int = 5
        transform_stages: int = 4
        accum_stages: int = 2
        dispatch_chunk: int = 4096
        dispatch_stages: int = 2
        fixed_token_count: bool = False
        expert_major_tasks: bool = False
        cache_weights: bool = False
        adaptive_cache_weights: bool = False
        balanced_token_tiles: bool = False
        balanced_token_alignment: int = 32
        spread_cluster_scheduling: bool = False
        dynamic_scheduling: bool = False

    for hidden in (4096, 5120):
        s1 = stage1_w8a16_skeleton_candidates(_StubW8Config, hidden, fixed_token_count=True)
        assert {c.tile_n for c in s1} == {128, 160, 192}
        assert all(c.accum_stages * c.tile_n + c.transform_stages * 64 <= 512 for c in s1)
        assert all(estimate_w8a16_shared_bytes(c) <= DEFAULT_SM100_OPTIN_SHARED_BYTES for c in s1)
        assert any(c.tile_n == 160 and c.transform_stages == 3 and c.load_stages == 5 for c in s1)
        assert any(c.tile_n == 192 and c.transform_stages == 2 and c.load_stages == 5 for c in s1)

    s2 = stage2_scheduler_candidates(_StubW8Config(tile_n=192, load_stages=5, transform_stages=2, dispatch_stages=1))
    assert len(s2) == 11
    assert len({format_kernel_label(c) for c in s2}) == 11
    assert {
        (c.balanced_token_alignment, c.spread_cluster_scheduling, c.dynamic_scheduling)
        for c in s2
        if c.balanced_token_tiles
    } == {
        (16, False, False),
        (16, False, True),
        (16, True, False),
        (16, True, True),
        (32, False, False),
        (32, False, True),
        (32, True, False),
        (32, True, True),
    }
    assert {(c.spread_cluster_scheduling, c.dynamic_scheduling) for c in s2 if not c.balanced_token_tiles} == {
        (False, True),
        (True, False),
        (True, True),
    }
    s3 = stage3_cache_candidates(_StubW8Config(tile_n=192, load_stages=5, transform_stages=2, dispatch_stages=1))
    assert len(s3) == 5

    def _eval(stage, batch):
        out = []
        for cfg in batch:
            lat = 200.0 if cfg.tile_n == 128 else (188.0 if cfg.tile_n == 160 else 182.0)
            if (
                cfg.balanced_token_tiles
                and cfg.balanced_token_alignment == 16
                and cfg.spread_cluster_scheduling
                and cfg.dynamic_scheduling
            ):
                lat -= 5.0
            if cfg.adaptive_cache_weights and cfg.expert_major_tasks:
                lat -= 4.0
            out.append(
                {
                    "_config": cfg,
                    "stage": stage,
                    "label": format_kernel_label(cfg),
                    "config": asdict(cfg),
                    "status": "ok",
                    "median_us": lat,
                    "p95_us": lat + 1.0,
                    "cta_count": 152,
                    "shared_bytes": estimate_w8a16_shared_bytes(cfg),
                    "error": None,
                }
            )
        return out

    best, records = run_staged_search(
        config_cls=_StubW8Config, hidden=4096, fixed_token_count=True, evaluate_batch=_eval, is_w8a16=True
    )
    assert (
        best.tile_n,
        best.transform_stages,
        best.balanced_token_tiles,
        best.spread_cluster_scheduling,
        best.dynamic_scheduling,
    ) == (
        192,
        2,
        True,
        True,
        True,
    )
    assert best.balanced_token_alignment == 16
    assert best.adaptive_cache_weights is True and best.expert_major_tasks is True
    assert records[0]["median_us"] == pytest.approx(173.0)

    class _W8Mismatch(Exception):
        pass

    mm_w8_miss = SimpleNamespace(
        resolve_moe_kernel_config=lambda *a, **kw: (_ for _ in ()).throw(_W8Mismatch("no entry")),
        compile_kernel=lambda kcfg, cache_dir=None: SimpleNamespace(config=kcfg),
        MoEKernelProfileMismatchError=_W8Mismatch,
    )
    layer = MegaMoELayer(_cfg(backend="megamoe", weight_dtype="mxfp8", activation_dtype="bf16", autotune=True), 0, None)
    layer.mm_config = SimpleNamespace(is_w8a16=True, combine_route_weights=False, world_size=4, num_experts=32, top_k=7)
    assert layer._resolve_kernel(mm_w8_miss, "NVIDIA GB200") == (None, "needs_autotune")

    w8_hit_cfg = _StubW8Config(tile_n=192, load_stages=4, transform_stages=2)
    mm_w8_hit = SimpleNamespace(
        resolve_moe_kernel_config=lambda *a, **kw: w8_hit_cfg,
        compile_kernel=lambda kcfg, cache_dir=None: SimpleNamespace(config=kcfg),
        MoEKernelProfileMismatchError=_W8Mismatch,
    )
    layer_hit = MegaMoELayer(
        _cfg(backend="megamoe", weight_dtype="mxfp8", activation_dtype="bf16", moe_profile="w8.json"), 0, None
    )
    layer_hit.mm_config = layer.mm_config
    kern, sel = layer_hit._resolve_kernel(mm_w8_hit, "NVIDIA GB200")
    assert kern.config == w8_hit_cfg and sel == "moe_profile"


def test_ragged_graph_cannot_reuse_fixed_token_profile():
    from dataclasses import replace
    from mscclpp_benchmark.moe_bench.backends.megamoe import MegaMoELayer

    cfg = _cfg(
        backend="megamoe",
        weight_dtype="mxfp8",
        activation_dtype="bf16",
        world_size=32,
        gpus_per_node=4,
        tokens_per_rank=205,
        volume="ragged",
        graph="layer",
        moe_profile="",
    )
    assert cfg.capacity_tokens == 256
    mm = SimpleNamespace(
        resolve_moe_kernel_config=lambda *a, **kw: SimpleNamespace(fixed_token_count=True),
        MoEKernelProfileMismatchError=ValueError,
    )
    layer = MegaMoELayer(cfg, 0, None)
    layer.mm_config = SimpleNamespace(is_w8a16=True, combine_route_weights=False, world_size=32)
    with pytest.raises(RuntimeError, match="equal input row counts"):
        layer._resolve_kernel(mm, "NVIDIA GB200")
    layer.config = replace(cfg, autotune=True)
    assert layer._resolve_kernel(mm, "NVIDIA GB200") == (None, "needs_autotune")
