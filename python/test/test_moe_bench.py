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
            "--sm-margin 0 --w4-profile --autotune --bootstrap-retries 2 --ranks-per-rack 4".split()
        ),
        world_size=8,
        gpus_per_node=8,
    )
    assert (mm.backend, mm.weight_dtype, mm.activation_dtype, mm.input_mode, mm.sm_margin, mm.w4_profile) == (
        "megamoe",
        "mxfp4",
        "mxfp8",
        "direct",
        0,
        "",
    )
    assert mm.autotune is True and mm.bootstrap_retries == 2 and mm.ranks_per_rack == 4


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
        ({"compute": "flashinfer", "comm": "deepep", "dispatch_dtype": "mxfp8_e4m3"}, "flashinfer"),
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
        ({"backend": "megamoe", "graph": "mlp"}, "megamoe"),
        ({"backend": "megamoe", "combine_mode": "direct_send"}, "direct_send"),
        ({"backend": "megamoe", "input_mode": "invalid"}, "input_mode"),
        ({"backend": "megamoe", "weight_dtype": "mxfp8", "activation_dtype": "mxfp8"}, "dtype pair"),
        ({"backend": "megamoe", "weight_dtype": "mxfp8", "activation_dtype": "bf16", "autotune": True}, "W8A16"),
        (
            {"backend": "megamoe", "weight_dtype": "mxfp4", "activation_dtype": "mxfp8", "activation_scale": 1.0},
            "activation_scale",
        ),
        (
            {"backend": "megamoe", "weight_dtype": "mxfp4", "activation_dtype": "fp8_static", "activation_scale": 0.0},
            "finite positive",
        ),
        ({"backend": "megamoe", "bootstrap_retries": 0}, "bootstrap_retries"),
        ({"backend": "megamoe", "world_size": 8, "gpus_per_node": 4, "ranks_per_rack": 3}, "ranks_per_rack"),
        ({"backend": "megamoe", "world_size": 144, "gpus_per_node": 4, "ranks_per_rack": 144}, "ranks_per_rack"),
        ({"backend": "megamoe", "ranks_per_rack": -1}, "ranks_per_rack"),
        ({"ranks_per_rack": 1}, "--backend megamoe"),
        ({"rtol": -1e-4}, "rtol"),
        ({"atol": float("-inf")}, "atol"),
    ]
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            MoEBenchConfig(**kwargs).validate()
    MoEBenchConfig(rtol=0.0, atol=0.0).validate()
    MoEBenchConfig(compute="flashinfer", comm="mscclpp-ep", layout="rank_major", dispatch_dtype="mxfp8_e4m3").validate()
    MoEBenchConfig(
        backend="megamoe", weight_dtype="mxfp4", activation_dtype="fp8_static", activation_scale=0.5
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
