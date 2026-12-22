# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""W4A8 cache and compile-contract tests; host cases need no GPU or compiler."""

import json
from pathlib import Path

import pytest

from mscclpp.megamoe import jit


@pytest.mark.parametrize(
    "fields",
    [
        {"tile_n": 32},
        {"tile_n": 64},
        {"tile_n": 96},
        {"tile_k": 64},
        {"load_stages": 1},
        {"load_stages": True},
        {"num_warps": 8},
        {"transfer_registers": 48},
        {"load_warps": 3},
        {"epilogue_tokens": 64},
        {"num_warps": 12, "epilogue_warps": 8},
        {"epilogue_warps": 8, "epilogue_registers": 224, "transfer_registers": 128},
        {"epilogue_registers": 201},
        {"dispatch_chunk": 768},
        {"dispatch_warps": 1},
        {"dispatch_warps": 3},
        {"dispatch_stages": 3},
        {"fixed_token_count": 1},
        {"expert_major_tasks": 1},
        {"cache_weights": 0},
        {"adaptive_cache_weights": 1},
        {"adaptive_cache_weights": "true"},
        {"adaptive_cache_weights": True, "cache_weights": True},
        {"balanced_token_tiles": 1},
        {"balanced_token_alignment": 8},
        {"balanced_token_alignment": 16.0},
        {"tile_n": 256, "balanced_token_tiles": True, "balanced_token_alignment": 32},
        {"offload_output_store": 1},
        {"offload_output_store": True, "dispatch_warps": 2},
        {"offload_output_store": True, "num_warps": 12},
        {"offload_output_store": True, "epilogue_warps": 8, "transfer_registers": 64, "epilogue_registers": 208},
        {"spread_cluster_scheduling": 1},
        {"dynamic_scheduling": 1},
        {"bulk_reduce_combine": 1},
        {"hybrid": 1},
        {"hybrid": True},
        {"cluster_size": 0},
        {"cluster_size": 3},
        {"cluster_size": True},
    ],
)
def test_w4a8_kernel_config_rejects_invalid(fields):
    with pytest.raises(ValueError):
        jit.W4A8KernelConfig(**fields)


@pytest.mark.parametrize("tile_n,stages", [(192, 6), (256, 5)])
def test_hybrid_requires_live_replica_producers(tile_n, stages):
    fields = dict(tile_n=tile_n, load_stages=stages, balanced_token_tiles=True, hybrid=True)
    for invalid in (
        dict(),
        dict(offload_output_store=True, dynamic_scheduling=True),
        dict(offload_output_store=True, bulk_reduce_combine=True),
        dict(epilogue_warps=8, transfer_registers=96, epilogue_registers=168),
    ):
        with pytest.raises(ValueError, match="hybrid"):
            jit.W4A8KernelConfig(**fields, **invalid)
    policy = jit.W4A8KernelConfig(**fields, offload_output_store=True)
    assert "-DMSCCLPP_MEGAMOE_W4_HYBRID=1" in jit._compile_definitions(policy)
    with pytest.raises(ValueError, match="single NVLink fabric"):
        jit.compile_kernel(policy, ranks_per_rack=16)
    assert jit.W4A8KernelConfig().hybrid is False


def test_default_and_tuned_policies_validate():
    assert jit.W4A8KernelConfig().tile_n == 128
    assert jit.W4A8KernelConfig().cluster_size == 2
    tuned = jit.W4A8KernelConfig(
        tile_n=128,
        load_stages=7,
        transfer_registers=64,
        epilogue_warps=8,
        epilogue_registers=208,
        dispatch_chunk=4096,
    )
    assert tuned.epilogue_warps == 8 and tuned.dispatch_chunk == 4096
    large = jit.W4A8KernelConfig(
        tile_n=192,
        load_stages=7,
        dispatch_chunk=2560,
        balanced_token_tiles=True,
        offload_output_store=True,
        spread_cluster_scheduling=True,
    )
    assert large.tile_n == 192 and large.load_stages == 7 and large.dispatch_chunk == 2560
    assert large.balanced_token_tiles and large.offload_output_store and large.spread_cluster_scheduling
    wide = jit.W4A8KernelConfig(tile_n=256, load_stages=5, bulk_reduce_combine=True)
    assert wide.tile_n == 256 and wide.load_stages == 5 and wide.bulk_reduce_combine is True
    assert jit.W4A8KernelConfig().bulk_reduce_combine is False


def test_builtin_requires_neither_compiler_nor_gpu(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("builtin must not inspect the JIT toolchain")

    monkeypatch.setattr(jit, "runtime_fingerprint", fail)
    monkeypatch.setattr(jit, "_tool", fail)
    compiled = jit.compile_kernel(jit.W4A8KernelConfig())
    assert compiled.key == "builtin" and compiled.path == ""
    assert jit.load_cached_kernel("builtin") == compiled


@pytest.fixture
def compiler_fixture(tmp_path, monkeypatch):
    package, source, cuda = [tmp_path / name for name in ("package", "source", "cuda")]
    for path in (
        package / "include/mscclpp/version.hpp",
        package / "lib/libmscclpp.so.0",
        source / "kernels/sm100/megamoe_w4a8.cu",
        source / "kernels/sm100/megamoe_w8a16.cu",
        source / "megamoe_launch.cu",
        source / "megamoe_jit.cu",
        source / "include/megamoe_kernel.hpp",
        source / "include/scal/cuda/sm100/umma.hpp",
        cuda / "lib64/libcudart.so",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    monkeypatch.setenv("CUDA_HOME", str(cuda))
    monkeypatch.setenv("MSCCLPP_MEGAMOE_CUDA_INCLUDE_DIRS", "")
    monkeypatch.setattr(jit, "_package_root", lambda: package)
    monkeypatch.setattr(jit, "_source_root", lambda: source)
    monkeypatch.setattr(jit, "runtime_fingerprint", lambda: {"native": "fixture", "driver": 13000, "arch": "sm_100f"})
    monkeypatch.setattr(jit, "_tool", lambda value, name: name)
    monkeypatch.setattr(jit, "_version", lambda tool: "release 13.0, V13.0.88")
    commands = []

    def run(command, log, timeout):
        commands.append(command)
        Path(command[command.index("-o") + 1]).write_bytes(b"compiled_fixture")

    monkeypatch.setattr(jit, "_run", run)
    return tmp_path / "cache", commands, package


def _tuned(**overrides):
    values = {"load_stages": 7}
    values.update(overrides)
    return jit.W4A8KernelConfig(**values)


def test_inter_rack_compile_is_opt_in_and_cache_separated(compiler_fixture):
    cache, commands, package = compiler_fixture
    (package / "include/doca_gpunetio_device.h").write_text("fixture")
    local = jit.compile_kernel(_tuned(), cache_dir=cache)
    assert "-DUSE_IBVERBS" not in commands[0]
    network = jit.compile_kernel(_tuned(), cache_dir=cache, ranks_per_rack=72)
    assert network.key != local.key
    assert "-DUSE_IBVERBS" in commands[4] and "-DMSCCLPP_MEGAMOE_JIT_RACK_SIZE=72" in commands[4]
    assert jit.load_cached_kernel(network.key, cache_dir=cache).cache_hit
    assert jit.compile_kernel(_tuned(), cache_dir=cache, ranks_per_rack=36).key != network.key


def test_compile_is_cached_and_uses_every_policy_flag(compiler_fixture):
    cache, commands, _ = compiler_fixture
    config = _tuned(
        tile_n=128,
        load_stages=8,
        transfer_registers=64,
        epilogue_warps=8,
        epilogue_registers=208,
        dispatch_chunk=4096,
        expert_major_tasks=True,
        cache_weights=True,
    )
    compiled = jit.compile_kernel(config, cache_dir=cache)
    assert compiled.key != "builtin" and not compiled.cache_hit and len(commands) == 4
    assert [Path(command[command.index("-c") + 1]).name for command in commands[:-1]] == [
        "megamoe_w4a8.cu",
        "megamoe_launch.cu",
        "megamoe_jit.cu",
    ]
    expected = {
        "-DMSCCLPP_MEGAMOE_W4_TILE_N=128",
        "-DMSCCLPP_MEGAMOE_W4_TILE_K=128",
        "-DMSCCLPP_MEGAMOE_W4_LOAD_STAGES=8",
        "-DMSCCLPP_MEGAMOE_W4_NUM_WARPS=16",
        "-DMSCCLPP_MEGAMOE_W4_TRANSFER_REGISTERS=64",
        "-DMSCCLPP_MEGAMOE_W4_LOAD_WARPS=2",
        "-DMSCCLPP_MEGAMOE_W4_EPILOGUE_TOKENS=32",
        "-DMSCCLPP_MEGAMOE_W4_EPILOGUE_WARPS=8",
        "-DMSCCLPP_MEGAMOE_W4_EPILOGUE_REGISTERS=208",
        "-DMSCCLPP_MEGAMOE_W4_DISPATCH_CHUNK=4096",
        "-DMSCCLPP_MEGAMOE_W4_DISPATCH_WARPS=4",
        "-DMSCCLPP_MEGAMOE_W4_DISPATCH_STAGES=1",
        "-DMSCCLPP_MEGAMOE_W4_FIXED_TOKEN_COUNT=0",
        "-DMSCCLPP_MEGAMOE_W4_EXPERT_MAJOR_TASKS=1",
        "-DMSCCLPP_MEGAMOE_W4_CACHE_WEIGHTS=1",
        "-DMSCCLPP_MEGAMOE_W4_ADAPTIVE_CACHE_WEIGHTS=0",
        "-DMSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_TILES=0",
        "-DMSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_ALIGNMENT=32",
        "-DMSCCLPP_MEGAMOE_W4_OFFLOAD_OUTPUT_STORE=0",
        "-DMSCCLPP_MEGAMOE_W4_SPREAD_CLUSTER_SCHEDULING=0",
        "-DMSCCLPP_MEGAMOE_W4_DYNAMIC_SCHEDULING=0",
        "-DMSCCLPP_MEGAMOE_W4_BULK_REDUCE_COMBINE=0",
        "-DMSCCLPP_MEGAMOE_W4_HYBRID=0",
        "-DMSCCLPP_MEGAMOE_W4_CLUSTER_SIZE=2",
    }
    for command in commands[:-1]:
        assert expected <= set(command)
        assert "--generate-code=arch=compute_100f,code=sm_100f" in command
        assert command[command.index("-o") + 1] in commands[-1]
    manifest = json.loads(Path(compiled.path).with_name("manifest.json").read_text())
    assert manifest["version"] == 3
    assert manifest["build"]["kernel_kind"] == "w4a8"
    assert manifest["build"]["config"] == {name: getattr(config, name) for name in config.__dataclass_fields__}
    loaded = jit.load_cached_kernel(compiled.key, cache_dir=cache)
    assert loaded.config == config and loaded.cache_hit
    assert jit.compile_kernel(config, cache_dir=cache).cache_hit
    assert len(commands) == 4


def test_tile_n192_jit_compile_definitions(compiler_fixture):
    cache, commands, _ = compiler_fixture
    config = jit.W4A8KernelConfig(
        tile_n=192,
        load_stages=7,
        dispatch_chunk=2560,
        balanced_token_tiles=True,
        balanced_token_alignment=16,
        offload_output_store=True,
        spread_cluster_scheduling=True,
        bulk_reduce_combine=True,
        dynamic_scheduling=True,
    )
    compiled = jit.compile_kernel(config, cache_dir=cache)
    assert compiled.key != "builtin" and not compiled.cache_hit
    expected = {
        "-DMSCCLPP_MEGAMOE_W4_TILE_N=192",
        "-DMSCCLPP_MEGAMOE_W4_LOAD_STAGES=7",
        "-DMSCCLPP_MEGAMOE_W4_DISPATCH_CHUNK=2560",
        "-DMSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_TILES=1",
        "-DMSCCLPP_MEGAMOE_W4_BALANCED_TOKEN_ALIGNMENT=16",
        "-DMSCCLPP_MEGAMOE_W4_OFFLOAD_OUTPUT_STORE=1",
        "-DMSCCLPP_MEGAMOE_W4_SPREAD_CLUSTER_SCHEDULING=1",
        "-DMSCCLPP_MEGAMOE_W4_DYNAMIC_SCHEDULING=1",
        "-DMSCCLPP_MEGAMOE_W4_BULK_REDUCE_COMBINE=1",
    }
    for command in commands[:-1]:
        assert expected <= set(command)
    assert jit.load_cached_kernel(compiled.key, cache_dir=cache).config == config


def test_fixed_and_cluster_options_have_distinct_cache_keys(compiler_fixture):
    cache, commands, _ = compiler_fixture
    configs = [
        _tuned(cluster_size=1),
        _tuned(cluster_size=2),
        _tuned(cluster_size=2, fixed_token_count=True),
    ]
    kernels = [jit.compile_kernel(config, cache_dir=cache) for config in configs]
    assert len({kernel.key for kernel in kernels}) == 3
    assert len(commands) == 12
    assert jit.load_cached_kernel(kernels[-1].key, cache_dir=cache).config.fixed_token_count is True


def test_cache_policies_have_distinct_keys_and_preserve_task_order(compiler_fixture):
    cache, commands, _ = compiler_fixture
    policies = [
        _tuned(),
        _tuned(cache_weights=True),
        _tuned(adaptive_cache_weights=True),
        _tuned(adaptive_cache_weights=True, expert_major_tasks=True),
    ]
    keys = set()
    for policy in policies:
        before = len(commands)
        kernel = jit.compile_kernel(policy, cache_dir=cache)
        keys.add(kernel.key)
        assert len(commands) == before + 4
        for command in commands[before : before + 3]:
            assert f"-DMSCCLPP_MEGAMOE_W4_ADAPTIVE_CACHE_WEIGHTS={int(policy.adaptive_cache_weights)}" in command
            assert f"-DMSCCLPP_MEGAMOE_W4_CACHE_WEIGHTS={int(policy.cache_weights)}" in command
            assert f"-DMSCCLPP_MEGAMOE_W4_EXPERT_MAJOR_TASKS={int(policy.expert_major_tasks)}" in command
        assert jit.load_cached_kernel(kernel.key, cache_dir=cache).config == policy
        assert jit.compile_kernel(policy, cache_dir=cache).cache_hit
        assert len(commands) == before + 4
    assert len(keys) == len(policies)
    assert jit.W4A8KernelConfig().adaptive_cache_weights is False


@pytest.mark.parametrize(
    "fields",
    [
        {"tile_n": 64},
        {"tile_n": 256},
        {"load_stages": 7},
        {"transform_stages": 5},
        {"accum_stages": 4},
        {"tile_n": 192, "transform_stages": 3, "accum_stages": 2},
        {"tile_n": 160, "transform_stages": 4, "accum_stages": 2},
        {"tile_n": 128, "transform_stages": 3, "accum_stages": 3},
        {"balanced_token_alignment": 64},
        {"balanced_token_alignment": 32.0},
        {"dynamic_scheduling": 1},
        {"cache_weights": True, "adaptive_cache_weights": True},
    ],
)
def test_w8a16_kernel_config_rejects_invalid(fields):
    with pytest.raises(ValueError):
        jit.W8A16KernelConfig(**fields)


def test_w8a16_jit_compile_definitions_and_cache(compiler_fixture):
    cache, commands, _ = compiler_fixture
    builtin = jit.compile_kernel(jit.W8A16KernelConfig(), cache_dir=cache)
    assert builtin.key == "builtin" and builtin.path == "" and not commands

    config = jit.W8A16KernelConfig(
        tile_n=192,
        load_stages=5,
        transform_stages=2,
        accum_stages=2,
        dispatch_chunk=2560,
        dispatch_stages=1,
        fixed_token_count=True,
        balanced_token_tiles=True,
        balanced_token_alignment=16,
        spread_cluster_scheduling=True,
        adaptive_cache_weights=True,
        expert_major_tasks=True,
        dynamic_scheduling=True,
    )
    compiled = jit.compile_kernel(config, cache_dir=cache)
    assert compiled.key != "builtin" and not compiled.cache_hit and len(commands) == 4
    assert [Path(command[command.index("-c") + 1]).name for command in commands[:-1]] == [
        "megamoe_w8a16.cu",
        "megamoe_launch.cu",
        "megamoe_jit.cu",
    ]
    expected = {
        "-DMSCCLPP_MEGAMOE_JIT_W8=1",
        "-DMSCCLPP_MEGAMOE_W8_TILE_N=192",
        "-DMSCCLPP_MEGAMOE_W8_LOAD_STAGES=5",
        "-DMSCCLPP_MEGAMOE_W8_TRANSFORM_STAGES=2",
        "-DMSCCLPP_MEGAMOE_W8_ACCUM_STAGES=2",
        "-DMSCCLPP_MEGAMOE_W8_DISPATCH_CHUNK=2560",
        "-DMSCCLPP_MEGAMOE_W8_DISPATCH_STAGES=1",
        "-DMSCCLPP_MEGAMOE_W8_FIXED_TOKEN_COUNT=1",
        "-DMSCCLPP_MEGAMOE_W8_BALANCED_TOKEN_TILES=1",
        "-DMSCCLPP_MEGAMOE_W8_BALANCED_TOKEN_ALIGNMENT=16",
        "-DMSCCLPP_MEGAMOE_W8_SPREAD_CLUSTER_SCHEDULING=1",
        "-DMSCCLPP_MEGAMOE_W8_DYNAMIC_SCHEDULING=1",
        "-DMSCCLPP_MEGAMOE_W8_ADAPTIVE_CACHE_WEIGHTS=1",
        "-DMSCCLPP_MEGAMOE_W8_EXPERT_MAJOR_TASKS=1",
    }
    for command in commands[:-1]:
        assert expected <= set(command)
    assert jit.load_cached_kernel(compiled.key, cache_dir=cache).config == config
    assert jit.compile_kernel(config, cache_dir=cache).cache_hit


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7)])
def test_sm100_family_capabilities_use_one_jit_target(capability):
    assert jit._ARCHITECTURES[capability] == "sm_100f"


@pytest.mark.parametrize("name", ["kernels/sm100/megamoe_w4a8.cu", "megamoe_launch.cu", "megamoe_jit.cu"])
def test_missing_translation_unit_is_reported(compiler_fixture, name):
    cache, commands, _ = compiler_fixture
    (jit._source_root() / name).unlink()
    with pytest.raises(FileNotFoundError, match="Required MegaMoE JIT source"):
        jit.compile_kernel(_tuned(), cache_dir=cache)
    assert not commands


def test_installed_source_bundle_is_discovered(tmp_path, monkeypatch):
    source = tmp_path / "share/mscclpp/megamoe"
    (source / "kernels/sm100").mkdir(parents=True)
    (source / "kernels/sm100/megamoe_w4a8.cu").write_text("fixture")
    monkeypatch.setattr(jit, "_package_root", lambda: tmp_path)
    assert jit._source_root() == source


def test_concurrent_requests_publish_only_one_build(compiler_fixture):
    from concurrent.futures import ThreadPoolExecutor

    cache, commands, _ = compiler_fixture
    config = _tuned()
    with ThreadPoolExecutor(max_workers=2) as pool:
        kernels = [
            future.result() for future in [pool.submit(jit.compile_kernel, config, cache_dir=cache) for _ in range(2)]
        ]
    assert kernels[0].key == kernels[1].key
    assert sorted(kernel.cache_hit for kernel in kernels) == [False, True]
    assert len(commands) == 4


def test_cache_lock_timeout_is_reported(tmp_path):
    with jit._cache_lock(tmp_path / "lock", 1):
        with pytest.raises(TimeoutError, match="cache lock"):
            with jit._cache_lock(tmp_path / "lock", 0.01):
                pytest.fail("a second lock must not be acquired")


def test_cache_only_loading_does_not_invoke_compiler(compiler_fixture, monkeypatch):
    cache, _, _ = compiler_fixture
    compiled = jit.compile_kernel(_tuned(), cache_dir=cache)

    def missing(*args, **kwargs):
        raise FileNotFoundError("toolchain removed")

    monkeypatch.setattr(jit, "_tool", missing)
    monkeypatch.setattr(jit, "_source_root", missing)
    assert jit.load_cached_kernel(compiled.key, cache_dir=cache).cache_hit


def test_changed_headers_or_config_get_new_cache_key(compiler_fixture):
    cache, commands, package = compiler_fixture
    first = jit.compile_kernel(_tuned(), cache_dir=cache)
    header = package / "include/mscclpp/version.hpp"
    header.write_text("changed header")
    second = jit.compile_kernel(_tuned(), cache_dir=cache)
    scal_header = jit._source_root() / "include/scal/cuda/sm100/umma.hpp"
    scal_header.write_text("changed scal header")
    third = jit.compile_kernel(_tuned(), cache_dir=cache)
    fourth = jit.compile_kernel(_tuned(load_stages=6), cache_dir=cache)
    assert len({first.key, second.key, third.key, fourth.key}) == 4
    assert len(commands) == 16


def test_corrupt_or_stale_cache_is_rejected(compiler_fixture, monkeypatch):
    cache, commands, _ = compiler_fixture
    module = jit.compile_kernel(_tuned(), cache_dir=cache)
    Path(module.path).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        jit.load_cached_kernel(module.key, cache_dir=cache)
    assert len(commands) == 4
    monkeypatch.setattr(jit, "runtime_fingerprint", lambda: {"native": "changed"})
    with pytest.raises(ValueError, match="Stale"):
        jit.load_cached_kernel(module.key, cache_dir=cache)


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_compile_timeout_must_be_bounded(timeout):
    with pytest.raises(ValueError, match="timeout"):
        jit.compile_kernel(jit.W4A8KernelConfig(), timeout=timeout)


def test_failed_compilation_is_not_published(compiler_fixture, monkeypatch):
    cache, _, _ = compiler_fixture

    def fail(command, log, timeout):
        raise RuntimeError("compile error")

    monkeypatch.setattr(jit, "_run", fail)
    with pytest.raises(RuntimeError, match="compile error"):
        jit.compile_kernel(_tuned(), cache_dir=cache)
    assert not list(cache.glob("*/manifest.json"))
