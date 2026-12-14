# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""CPU-only contracts for external MegaMoE W4A8 and W8A16 JIT policy profiles."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
from mscclpp.megamoe import (
    MegaMoEConfig,
    MoEKernelProfileMismatchError,
    profiles,
    resolve_moe_kernel_config,
)
from mscclpp.megamoe.jit import W4A8KernelConfig, W8A16KernelConfig


@pytest.fixture(autouse=True)
def gb300_device(monkeypatch):
    monkeypatch.setattr(profiles, "_current_gpu_name", lambda: "NVIDIA GB300")


def _config(tokens=128, world_size=32, **overrides):
    fields = {
        "rank": 0,
        "world_size": world_size,
        "max_tokens": tokens,
        "hidden": 4096,
        "intermediate": 6656,
        "num_experts": 32 * world_size,
        "top_k": 8,
    }
    fields.update(overrides)
    return MegaMoEConfig(**fields)


@pytest.mark.parametrize(
    "tokens,tile_k,load_stages,dispatch_warps,dispatch_stages",
    [
        (32, 128, 8, 2, 2),
        (64, 128, 8, 2, 1),
        (128, 128, 8, 2, 2),
        (256, 128, 8, 2, 1),
        (512, 128, 8, 2, 1),
        (1024, 256, 4, 4, 1),
    ],
)
def test_packaged_gb300_ep32_dynamic_n128_policy(tokens, tile_k, load_stages, dispatch_warps, dispatch_stages):
    assert resolve_moe_kernel_config(_config(tokens)) == W4A8KernelConfig(
        tile_n=128,
        tile_k=tile_k,
        load_stages=load_stages,
        num_warps=16,
        transfer_registers=128,
        load_warps=2,
        epilogue_tokens=32,
        epilogue_warps=4,
        epilogue_registers=224,
        dispatch_chunk=4096,
        dispatch_warps=dispatch_warps,
        dispatch_stages=dispatch_stages,
        fixed_token_count=True,
        expert_major_tasks=False,
        cache_weights=False,
        cluster_size=2,
        adaptive_cache_weights=False,
    )


def test_packaged_profiles_contain_gb300_and_gb200_ep32_token_buckets():
    profile = profiles._load_profiles()
    assert set(profile) == {"version", "kind", "GB300", "GB200"}
    assert profile["version"] == 1
    entries = profile["GB300"]["entries"]
    assert len(entries) == 6
    assert {entry["match"]["max_tokens"] for entry in entries} == {32, 64, 128, 256, 512, 1024}
    for entry in entries:
        assert entry["match"] == {
            "world_size": 32,
            "max_tokens": entry["match"]["max_tokens"],
            "hidden": 4096,
            "intermediate": 6656,
            "local_experts": 32,
            "top_k": 8,
            "gate_up_clamp": "negative",
            "weight_dtype": "mxfp4",
        }
        assert entry["config"]["tile_n"] == 128
    gb200_entries = profile["GB200"]["entries"]
    assert len(gb200_entries) == 3
    assert {entry["match"]["max_tokens"] for entry in gb200_entries} == {320, 640, 1280}
    expected_tile_n = {320: 192, 640: 192, 1280: 256}
    for entry in gb200_entries:
        assert entry["match"] == {
            "world_size": 32,
            "max_tokens": entry["match"]["max_tokens"],
            "hidden": 4096,
            "intermediate": 6656,
            "local_experts": 4,
            "top_k": 8,
            "gate_up_clamp": "negative",
            "weight_dtype": "mxfp4",
        }
        assert entry["config"]["tile_n"] == expected_tile_n[entry["match"]["max_tokens"]]


@pytest.mark.parametrize(
    "max_tokens,tile_n,load_stages,dispatch_chunk,dispatch_stages,bulk_reduce_combine",
    [
        (320, 192, 6, 4096, 1, False),
        (640, 192, 6, 4096, 1, False),
        (1280, 256, 5, 2048, 2, True),
    ],
)
@pytest.mark.parametrize("device_name", ["GB200", "NVIDIA GB200"])
def test_packaged_gb200_ep32_policy(
    max_tokens, tile_n, load_stages, dispatch_chunk, dispatch_stages, bulk_reduce_combine, device_name
):
    config = _config(tokens=max_tokens, num_experts=4 * 32)
    assert resolve_moe_kernel_config(config, device_name=device_name) == W4A8KernelConfig(
        tile_n=tile_n,
        tile_k=128,
        load_stages=load_stages,
        num_warps=16,
        transfer_registers=128,
        load_warps=2,
        epilogue_tokens=32,
        epilogue_warps=4,
        epilogue_registers=224,
        dispatch_chunk=dispatch_chunk,
        dispatch_warps=4,
        dispatch_stages=dispatch_stages,
        fixed_token_count=False,
        expert_major_tasks=False,
        cache_weights=False,
        cluster_size=2,
        adaptive_cache_weights=False,
        balanced_token_tiles=True,
        offload_output_store=True,
        spread_cluster_scheduling=True,
        bulk_reduce_combine=bulk_reduce_combine,
    )


@pytest.mark.parametrize("device_name", ["GB300", "NVIDIA GB300"])
def test_explicit_device_name_selects_gpu_section(device_name):
    policy = resolve_moe_kernel_config(_config(), device_name=device_name)
    assert policy == resolve_moe_kernel_config(_config())


def test_offline_device_selection_does_not_query_cuda(monkeypatch):
    def unexpected_device_query():
        raise AssertionError("explicit device selection must not query CUDA")

    monkeypatch.setattr(profiles, "_current_gpu_name", unexpected_device_query)
    assert resolve_moe_kernel_config(_config(), device_name="GB300").tile_n == 128
    assert resolve_moe_kernel_config(_config(tokens=320, num_experts=4 * 32), device_name="GB200").tile_n == 192


def test_detected_gpu_cannot_fall_back_to_other_gpu(monkeypatch):
    monkeypatch.setattr(profiles, "_current_gpu_name", lambda: "NVIDIA B200")
    with pytest.raises(MoEKernelProfileMismatchError, match="GPU 'B200'"):
        resolve_moe_kernel_config(_config())
    monkeypatch.setattr(profiles, "_current_gpu_name", lambda: "NVIDIA GB200")
    with pytest.raises(MoEKernelProfileMismatchError, match="GPU 'GB200'"):
        resolve_moe_kernel_config(_config())


def test_explicit_gpu_cannot_fall_back_to_other_gpu():
    with pytest.raises(MoEKernelProfileMismatchError, match="GPU 'B200'"):
        resolve_moe_kernel_config(_config(), device_name="B200")
    with pytest.raises(MoEKernelProfileMismatchError, match="GPU 'GB200'"):
        resolve_moe_kernel_config(_config(), device_name="GB200")


@pytest.mark.parametrize("device_name", ["version", "kind"])
def test_metadata_keys_are_not_gpu_profiles(device_name):
    with pytest.raises(MoEKernelProfileMismatchError, match="no MegaMoE kernel profile for GPU"):
        resolve_moe_kernel_config(_config(), device_name=device_name)


@pytest.mark.parametrize("device_name", ["", " ", 123])
def test_invalid_device_name_is_rejected(device_name):
    with pytest.raises(ValueError, match="GPU device name"):
        resolve_moe_kernel_config(_config(), device_name=device_name)


def test_same_workload_can_have_distinct_policies_per_gpu(tmp_path):
    profile = profiles._load_profiles()
    profile["GB200"] = deepcopy(profile["GB300"])
    profile["GB200"]["entries"][0]["config"]["load_stages"] = 7
    path = tmp_path / "gpus.json"
    path.write_text(json.dumps(profile))
    assert resolve_moe_kernel_config(_config(32), profile_path=path, device_name="GB200").load_stages == 7
    assert resolve_moe_kernel_config(_config(32), profile_path=path, device_name="GB300").load_stages == 8


@pytest.mark.parametrize(
    "world_size,tokens,hidden,intermediate,local_experts",
    [(world_size, tokens, 8192, 4096, 16) for world_size in (4, 32) for tokens in (16, 32, 64, 128)]
    + [(4, tokens, 4096, 6656, 32) for tokens in (128, 190)],
)
def test_removed_packaged_shapes_require_external_profiles(world_size, tokens, hidden, intermediate, local_experts):
    config = _config(
        tokens,
        world_size,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=local_experts * world_size,
    )
    with pytest.raises(MoEKernelProfileMismatchError, match="no exact"):
        resolve_moe_kernel_config(config)


@pytest.mark.parametrize(
    "config",
    [
        _config(8),
        _config(128, 2),
        _config(128, hidden=9216),
        _config(128, intermediate=4608),
        _config(128, num_experts=32),
        _config(128, top_k=7),
        _config(128, gate_up_clamp=0.125),
        _config(128, weight_dtype="mxfp8"),
        _config(48),
        _config(32, 4),
    ],
)
def test_profile_requires_an_exact_match(config):
    with pytest.raises(MoEKernelProfileMismatchError, match="no exact"):
        resolve_moe_kernel_config(config)


def test_profile_schema_rejects_unknown_policy_fields(tmp_path):
    packaged = Path(__file__).parents[1] / "mscclpp" / "megamoe" / "megamoe_profiles.json"
    value = json.loads(packaged.read_text())
    value["GB300"]["entries"][0]["config"]["unknown"] = 1
    path = tmp_path / "moe.json"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="expected fields"):
        profiles._load_profiles(path)


@pytest.mark.parametrize("tile_n", [32, 64])
def test_external_profiles_reject_removed_tile_sizes(tmp_path, tile_n):
    profile = profiles._load_profiles()
    profile["GB300"]["entries"][0]["config"]["tile_n"] = tile_n
    path = tmp_path / "removed_tile.json"
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="tile_n"):
        profiles._load_profiles(path)


def test_external_profiles_accept_arbitrary_shapes(tmp_path):
    profile = profiles._load_profiles()
    profile["GB300"]["entries"] = profile["GB300"]["entries"][:1]
    entry = profile["GB300"]["entries"][0]
    entry["match"].update(world_size=4, max_tokens=190, hidden=8192, intermediate=4608, local_experts=16, top_k=7)
    entry["config"]["tile_n"] = 128
    path = tmp_path / "external.json"
    path.write_text(json.dumps(profile))
    config = _config(190, 4, hidden=8192, intermediate=4608, num_experts=64, top_k=7)
    assert resolve_moe_kernel_config(config, profile_path=path) == W4A8KernelConfig(**entry["config"])


def test_profiles_default_optional_optimization_flags_off(tmp_path):
    profile = profiles._load_profiles()
    for entry in profile["GB300"]["entries"]:
        for flag in ("expert_major_tasks", "cache_weights", "adaptive_cache_weights"):
            entry["config"].pop(flag)
    path = tmp_path / "optional_flags.json"
    path.write_text(json.dumps(profile))
    assert all(
        entry["config"]["expert_major_tasks"] is False
        and entry["config"]["cache_weights"] is False
        and entry["config"]["adaptive_cache_weights"] is False
        for entry in profiles._load_profiles(path)["GB300"]["entries"]
    )


def test_autotune_save_moe_profile_entry_supports_w4a8_and_w8a16_in_same_file(tmp_path):
    from mscclpp_benchmark.moe_bench.backends.megamoe_autotune import save_moe_profile_entry

    path = tmp_path / "tuned_moe.json"
    cfg_w4_128 = _config(tokens=128, world_size=4, hidden=5120, intermediate=2688, num_experts=32, top_k=14)
    cfg_w4_512 = _config(tokens=512, world_size=4, hidden=5120, intermediate=2688, num_experts=32, top_k=14)
    cfg_w8_128 = _config(
        tokens=128,
        world_size=4,
        hidden=5120,
        intermediate=2688,
        num_experts=32,
        top_k=14,
        weight_dtype="mxfp8",
    )
    kcfg_w4_a = W4A8KernelConfig(tile_n=192, load_stages=7, dispatch_chunk=2560, fixed_token_count=True)
    kcfg_w4_b = W4A8KernelConfig(
        tile_n=256,
        load_stages=6,
        dispatch_chunk=2048,
        dispatch_stages=2,
        fixed_token_count=True,
        balanced_token_tiles=True,
        offload_output_store=True,
        spread_cluster_scheduling=True,
    )
    kcfg_w4_a2 = W4A8KernelConfig(
        tile_n=192, load_stages=7, dispatch_chunk=2560, fixed_token_count=True, adaptive_cache_weights=True
    )
    kcfg_w8 = W8A16KernelConfig(
        tile_n=192,
        load_stages=4,
        transform_stages=2,
        accum_stages=2,
        dispatch_chunk=4096,
        dispatch_stages=2,
        fixed_token_count=True,
        balanced_token_tiles=True,
        adaptive_cache_weights=True,
        expert_major_tasks=True,
    )

    for mm_cfg, kcfg in (
        (cfg_w4_128, kcfg_w4_a),
        (cfg_w4_512, kcfg_w4_b),
        (cfg_w8_128, kcfg_w8),
        (cfg_w4_128, kcfg_w4_a2),
    ):
        save_moe_profile_entry(
            path,
            mm_config=mm_cfg,
            kernel_config=kcfg,
            device_name="NVIDIA GB200",
            routing="lognormal",
            expert_placement="balanced",
        )

    loaded = profiles._load_profiles(path)
    assert len(loaded["GB200"]["entries"]) == 3
    assert resolve_moe_kernel_config(cfg_w4_128, profile_path=path, device_name="GB200") == kcfg_w4_a2
    assert resolve_moe_kernel_config(cfg_w4_512, profile_path=path, device_name="GB200") == kcfg_w4_b
    assert resolve_moe_kernel_config(cfg_w8_128, profile_path=path, device_name="GB200") == kcfg_w8


def test_legacy_w4a8_profile_kind_and_omitted_weight_dtype_still_load(tmp_path):
    profile = profiles._load_profiles()
    profile["kind"] = "mscclpp-native-megamoe-w4a8-kernel-profiles"
    for entry in profile["GB300"]["entries"]:
        entry["match"].pop("weight_dtype", None)
    path = tmp_path / "legacy_w4a8.json"
    path.write_text(json.dumps(profile))
    assert resolve_moe_kernel_config(_config(128), profile_path=path, device_name="GB300").tile_n == 128
    with pytest.raises(MoEKernelProfileMismatchError, match="no exact"):
        resolve_moe_kernel_config(_config(128, weight_dtype="mxfp8"), profile_path=path, device_name="GB300")


def test_w8a16_profile_rejects_invalid_tmem_budget_and_w4_fields(tmp_path):
    from mscclpp_benchmark.moe_bench.backends.megamoe_autotune import save_moe_profile_entry

    path = tmp_path / "bad_w8.json"
    cfg_w8 = _config(
        tokens=256, world_size=4, hidden=4096, intermediate=4608, num_experts=32, top_k=7, weight_dtype="mxfp8"
    )
    save_moe_profile_entry(
        path,
        mm_config=cfg_w8,
        kernel_config=W8A16KernelConfig(tile_n=160, load_stages=5, transform_stages=3, accum_stages=2),
        device_name="NVIDIA GB200",
        routing="balanced",
        expert_placement="default",
    )
    data = json.loads(path.read_text())
    data["GB200"]["entries"][0]["config"]["transform_stages"] = 4
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="512-column TMEM"):
        profiles._load_profiles(path)

    data["GB200"]["entries"][0]["config"]["transform_stages"] = 3
    data["GB200"]["entries"][0]["config"]["offload_output_store"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="expected fields"):
        profiles._load_profiles(path)


@pytest.mark.parametrize("expert_major_tasks,cache_weights", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("cluster_size", [1, 2])
def test_w4a8_profiles_select_optimization_flags_per_token_bucket(
    tmp_path, expert_major_tasks, cache_weights, cluster_size
):
    profile = profiles._load_profiles()
    entries = {entry["match"]["max_tokens"]: entry for entry in profile["GB300"]["entries"]}
    small, large = entries[32], entries[64]
    profile["GB300"]["entries"] = [small, large]
    small["config"]["expert_major_tasks"] = False
    small["config"]["cache_weights"] = False
    small["config"]["adaptive_cache_weights"] = False
    small["config"]["cluster_size"] = cluster_size
    large["config"]["expert_major_tasks"] = expert_major_tasks
    large["config"]["cache_weights"] = cache_weights
    large["config"]["adaptive_cache_weights"] = False
    large["config"]["cluster_size"] = 2
    path = tmp_path / "policies.json"
    path.write_text(json.dumps(profile))
    small_policy = resolve_moe_kernel_config(_config(32), profile_path=path)
    large_policy = resolve_moe_kernel_config(_config(64), profile_path=path)
    assert small_policy.expert_major_tasks is False and small_policy.cache_weights is False
    assert small_policy.cluster_size == cluster_size
    assert large_policy.cluster_size == 2
    assert large_policy.expert_major_tasks is expert_major_tasks
    assert large_policy.cache_weights is cache_weights


def test_w4a8_profile_without_cluster_size_defaults_to_two_ctas(tmp_path):
    profile = profiles._load_profiles()
    for entry in profile["GB300"]["entries"]:
        entry["config"].pop("cluster_size")
    path = tmp_path / "optional_cluster.json"
    path.write_text(json.dumps(profile))
    assert all(entry["config"]["cluster_size"] == 2 for entry in profiles._load_profiles(path)["GB300"]["entries"])


def test_profiles_roundtrip_adaptive_cache_policy(tmp_path):
    profile = profiles._load_profiles()
    for entry in profile["GB300"]["entries"]:
        entry["config"]["cache_weights"] = False
        entry["config"]["adaptive_cache_weights"] = True
    path = tmp_path / "adaptive.json"
    path.write_text(json.dumps(profile))
    policy = resolve_moe_kernel_config(_config(), profile_path=path)
    assert policy.adaptive_cache_weights is True
    assert policy.cache_weights is False

    profile["GB300"]["entries"][0]["config"]["cache_weights"] = True
    path.write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="mutually exclusive"):
        profiles._load_profiles(path)


def test_profile_schema_rejects_duplicates_and_versions(tmp_path):
    packaged = Path(__file__).parents[1] / "mscclpp" / "megamoe" / "megamoe_profiles.json"
    value = json.loads(packaged.read_text())
    value["GB300"]["entries"].append(value["GB300"]["entries"][0])
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="duplicate"):
        profiles._load_profiles(duplicate)
    value["GB300"]["entries"].pop()
    value["version"] = 2
    version = tmp_path / "version.json"
    version.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="version"):
        profiles._load_profiles(version)


def test_flat_legacy_profile_is_rejected(tmp_path):
    profile = profiles._load_profiles()
    legacy = {"version": 1, "kind": profile["kind"], **profile["GB300"]}
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="GPU profile"):
        profiles._load_profiles(path)


def test_profile_requires_gpu_sections(tmp_path):
    profile = profiles._load_profiles()
    empty = {"version": profile["version"], "kind": profile["kind"]}
    path = tmp_path / "empty.json"
    path.write_text(json.dumps(empty))
    with pytest.raises(ValueError, match="GPU sections"):
        profiles._load_profiles(path)
