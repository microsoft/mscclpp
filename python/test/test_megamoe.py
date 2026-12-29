# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Host-side W4A8 MegaMoE API and quantization tests."""

import pytest

from mscclpp.megamoe import MegaMoEConfig
from mscclpp.megamoe._quantization import (
    dequantize_fp8_static,
    dequantize_mxfp4,
    dequantize_mxfp8,
    quantize_fp8_static,
    quantize_mxfp4,
    quantize_mxfp8,
)
from mscclpp.megamoe.jit import W4A8KernelConfig

from .megamoe_helpers import make_weights as _weights, reference_output as _reference


def _config(**overrides):
    fields = dict(rank=0, world_size=4, max_tokens=32, hidden=4096, intermediate=4352, num_experts=64, top_k=7)
    fields.update(overrides)
    return MegaMoEConfig(**fields)


def test_effective_kernel_config_routing():
    from unittest.mock import Mock

    from mscclpp.megamoe import MegaMoE
    from mscclpp.megamoe.jit import CompiledKernel, load_cached_kernel

    moe = MegaMoE.__new__(MegaMoE)
    moe.config = _config()
    moe._kernel = load_cached_kernel("builtin")
    moe._native = Mock(kernel_routing=(False, "ordinary"), kernel_epilogue_registers=224)
    builtin = moe.effective_kernel_config
    assert builtin["hybrid"] is False and builtin["split_eligible"] is False
    assert builtin["routing_mode"] == "ordinary"

    policy = W4A8KernelConfig(
        hybrid=True, tile_n=192, load_stages=6, balanced_token_tiles=True, offload_output_store=True
    )
    moe._kernel = CompiledKernel(policy, "/cached/kernel.so", "a" * 64, cache_hit=True)
    # Hold the request fixed: the adapter must report the native result, not predict it.
    for eligible, mode, registers in (
        (False, "ordinary", 224),
        (True, "ordinary", 224),
        (True, "striped", 192),
        (False, "panelized", 224),
    ):
        moe._native.kernel_routing = eligible, mode
        moe._native.kernel_epilogue_registers = registers
        effective = moe.effective_kernel_config
        assert effective["hybrid"] is True and effective["split_eligible"] is eligible
        assert effective["routing_mode"] == mode
        assert effective["epilogue_registers"] == registers and moe.kernel_config.epilogue_registers == 224

    moe._native.kernel_routing = None
    with pytest.raises(RuntimeError, match="recompile"):
        _ = moe.effective_kernel_config
    moe._kernel = CompiledKernel(W4A8KernelConfig(load_stages=7), "/legacy/kernel.so", "b" * 64, cache_hit=True)
    legacy = moe.effective_kernel_config
    assert legacy["hybrid"] is False and legacy["split_eligible"] is False and legacy["routing_mode"] == "ordinary"

    moe.config = _config(weight_dtype="mxfp8")
    moe._kernel = load_cached_kernel("builtin", weight_dtype="mxfp8")
    w4_only = {"activation_stages", "hybrid", "split_eligible", "routing_mode"}
    assert set(moe.effective_kernel_config) == (set(builtin) - w4_only) | {"transform_stages"}


def test_config_dimensions_and_policy():
    config = _config(sm_margin=32)
    assert config.local_experts == 16
    assert config.intermediate == 4352
    assert config.sm_margin == 32
    assert W4A8KernelConfig().cluster_size == 2


@pytest.mark.parametrize("weight_dtype", ["mxfp4", "mxfp8"])
def test_config_accepts_small_aligned_hidden(weight_dtype):
    assert _config(hidden=128, weight_dtype=weight_dtype).hidden == 128


def test_config_preserves_positional_gate_clamp():
    config = MegaMoEConfig(0, 4, 32, 4096, 4352, 64, 7, 32, 0.125)
    assert config.gate_up_clamp == 0.125


@pytest.mark.parametrize(
    "override",
    [
        {"rank": 4},
        {"world_size": 0},
        {"world_size": 73},
        {"max_tokens": 0},
        {"max_tokens": True},
        {"hidden": 0},
        {"hidden": 4097},
        {"intermediate": 0},
        {"num_experts": 63},
        {"top_k": 0},
        {"top_k": 33},
        {"sm_margin": -1},
        {"world_size": 1, "num_experts": 1, "top_k": 1},
        {"gate_up_clamp": float("nan")},
        {"gate_up_clamp": float("inf")},
        {"max_tokens": 2**30},
        {"hidden": 2**31},
        {"weight_dtype": "fp8"},
        {"weight_dtype": "mxfp8", "activation_dtype": "fp8_static"},
        {"weight_dtype": "mxfp8", "activation_scale": 1.0},
        {"activation_scale": 0.0},
        {"activation_scale": -1.0},
        {"activation_scale": float("nan")},
        {"combine_route_weights": 1},
        {"compute_only": 1},
        {"swiglu_bf16_round": 1},
        {"mxfp8_quant_fast_math": 1},
        {"weight_dtype": "mxfp8", "mxfp8_quant_fast_math": True},
        {"activation_dtype": "fp8_static", "mxfp8_quant_fast_math": True},
    ],
)
def test_config_rejects_invalid(override):
    with pytest.raises(ValueError):
        _config(**override)


def test_w8a16_config_and_local_expert():
    cfg = _config(weight_dtype="mxfp8")
    assert cfg.is_w8a16
    assert cfg.weight_dtype == "mxfp8"
    assert cfg.activation_dtype == "bf16"
    cfg_bf16 = _config(activation_dtype="bf16")
    assert cfg_bf16.is_w8a16
    assert cfg_bf16.weight_dtype == "mxfp8"
    local_cfg = _config(
        world_size=1,
        max_tokens=16,
        hidden=4096,
        intermediate=4608,
        num_experts=1,
        top_k=1,
        weight_dtype="mxfp8",
    )
    assert local_cfg.is_w8a16 and local_cfg.local_experts == 1


def test_static_fp8_config_and_roundtrip():
    torch = pytest.importorskip("torch")
    cfg = _config(activation_scale=0.125)
    assert cfg.is_static_fp8
    assert cfg.activation_dtype == "fp8_static"
    assert cfg.activation_scale == 0.125
    cfg_default_scales = _config(activation_dtype="fp8_static")
    assert cfg_default_scales.is_static_fp8
    assert cfg_default_scales.activation_scale == 1.0
    source = torch.linspace(-2.0, 2.0, 64, dtype=torch.float32).reshape(2, 32)
    q = quantize_fp8_static(source, 0.05)
    assert q.dtype == torch.float8_e4m3fn and q.shape == (2, 32)
    restored = dequantize_fp8_static(q, 0.05, dtype=torch.float32)
    torch.testing.assert_close(restored, source, atol=0.1, rtol=0.1)


def test_mxfp8_activation_roundtrip():
    torch = pytest.importorskip("torch")
    source = torch.arange(-64, 64, dtype=torch.float32).reshape(2, 64) / 64
    values, scales = quantize_mxfp8(source)
    assert values.shape == (2, 64)
    assert values.dtype == torch.float8_e4m3fn
    assert scales.shape == (2, 2) and scales.dtype == torch.uint8
    restored = dequantize_mxfp8(values, scales, dtype=torch.float32)
    torch.testing.assert_close(restored, source, atol=0.07, rtol=0.13)


def test_mxfp8_zeros_and_scale_layout():
    torch = pytest.importorskip("torch")
    values, scales = quantize_mxfp8(torch.zeros(2, 128, 32))
    assert torch.all(scales == 127)
    assert torch.count_nonzero(dequantize_mxfp8(values, scales)) == 0
    with pytest.raises(ValueError, match="scales"):
        dequantize_mxfp8(values, scales.squeeze(-1))
    with pytest.raises(ValueError, match="divisible by 32"):
        quantize_mxfp8(torch.ones(2, 31))
    with pytest.raises(ValueError, match="finite"):
        quantize_mxfp8(torch.full((2, 32), float("nan")))


def test_mxfp4_canonical_rounding_and_layout():
    torch = pytest.importorskip("torch")
    source = torch.tensor(
        [0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 6.0] * 2,
        dtype=torch.float32,
    ).reshape(1, 32)
    expected = torch.tensor(
        [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, -0.0, -1.0, -1.0, -2.0, -2.0, -4.0, -4.0, 6.0] * 2,
        dtype=torch.float32,
    ).reshape(1, 32)
    values, scales = quantize_mxfp4(source)
    assert values.shape == (1, 16) and values.dtype == torch.uint8
    assert scales.shape == (1, 1) and scales.item() == 127
    torch.testing.assert_close(dequantize_mxfp4(values, scales, dtype=torch.float32), expected, rtol=0, atol=0)
    zeros, zero_scales = quantize_mxfp4(torch.zeros(2, 64))
    assert torch.count_nonzero(zeros) == 0 and torch.all(zero_scales == 127)
    with pytest.raises(ValueError, match="scales"):
        dequantize_mxfp4(values, scales.expand(1, 2))
    with pytest.raises(ValueError, match="divisible by 32"):
        quantize_mxfp4(torch.ones(2, 31))


def test_native_w8a16_local_and_shared_expert_graph():
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires native MegaMoE on an SM100-family GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    config = _config(
        world_size=1,
        max_tokens=33,
        hidden=4096,
        intermediate=4608,
        num_experts=1,
        top_k=1,
        sm_margin=32,
        weight_dtype="mxfp8",
    )
    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    generator = torch.Generator(device=device).manual_seed(1729)
    source1 = torch.randn((1, 9216, 4096), generator=generator, device=device).mul_(0.03125)
    source2 = torch.randn((1, 4096, 4608), generator=generator, device=device).mul_(0.03125)
    fc1, scale1 = quantize_mxfp8(source1)
    fc2, scale2 = quantize_mxfp8(source2)
    first = dequantize_mxfp8(fc1, scale1, dtype=torch.bfloat16).float()[0]
    second = dequantize_mxfp8(fc2, scale2, dtype=torch.bfloat16).float()[0]
    context = MegaMoE(config, Communicator(bootstrap), fc1, scale1, fc2, scale2)
    inputs = torch.randn((33, 4096), generator=generator, device=device, dtype=torch.bfloat16).mul_(0.125)
    ids = torch.zeros((33, 1), dtype=torch.int32, device=device)
    ids[::5] = -1
    scores = torch.rand((33, 1), generator=generator, device=device, dtype=torch.float32)

    gate, up = (inputs.float() @ first.T).chunk(2, dim=-1)
    shared_hidden = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
    expected_shared = (shared_hidden.float() @ second.T).to(torch.bfloat16)
    out_shared = context.forward_shared(inputs)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_shared, expected_shared, rtol=0.02, atol=0.001)

    active = (ids[:, 0] == 0).unsqueeze(-1)
    weighted_hidden = (torch.nn.functional.silu(gate) * up * torch.where(active, scores, 0.0)).to(torch.bfloat16)
    expected_local = torch.where(active, (weighted_hidden.float() @ second.T).to(torch.bfloat16), 0)
    out_local = context(inputs, ids, scores)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_local, expected_local, rtol=0.02, atol=0.001)
    del context


def test_native_w8a16_routed_and_graph():
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires native MegaMoE on an SM100-family GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    config = _config(
        world_size=1,
        max_tokens=65,
        hidden=4096,
        intermediate=4608,
        num_experts=4,
        top_k=2,
        sm_margin=sm_count - 8,
        gate_up_clamp=0.125,
        weight_dtype="mxfp8",
    )
    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    generator = torch.Generator(device=device).manual_seed(4189)
    source1 = torch.randn((4, 9216, 4096), generator=generator, device=device).mul_(0.03125)
    source2 = torch.randn((4, 4096, 4608), generator=generator, device=device).mul_(0.03125)
    fc1, sf1 = quantize_mxfp8(source1)
    fc2, sf2 = quantize_mxfp8(source2)
    context = MegaMoE(config, Communicator(bootstrap), fc1, sf1, fc2, sf2)
    assert context.effective_kernel_config["tile_n"] == 128
    assert context.effective_kernel_config["transform_stages"] == 4
    first = dequantize_mxfp8(fc1, sf1, dtype=torch.bfloat16).float()
    second = dequantize_mxfp8(fc2, sf2, dtype=torch.bfloat16).float()
    inputs = torch.randn((65, 4096), generator=generator, device=device, dtype=torch.bfloat16).mul_(0.125)
    ids = torch.arange(65, device=device, dtype=torch.int32).remainder(4)
    ids = torch.stack((ids, (ids + 1).remainder(4)), dim=1).contiguous()
    scores = torch.rand((65, 2), generator=generator, device=device)
    scores /= scores.sum(dim=1, keepdim=True)
    output = torch.empty_like(inputs)

    def reference(tokens):
        partial = torch.zeros((tokens, 2, 4096), device=device, dtype=torch.float32)
        for expert in range(4):
            rows, slots = torch.where(ids[:tokens] == expert)
            if rows.numel() == 0:
                continue
            gate, up = (inputs[rows].float() @ first[expert].T).chunk(2, dim=-1)
            gate = gate.clamp(max=0.125)
            up = up.clamp(-0.125, 0.125)
            hidden = (torch.nn.functional.silu(gate) * up * scores[rows, slots, None]).to(torch.bfloat16)
            partial[rows, slots] = (hidden.float() @ second[expert].T).to(torch.bfloat16).float()
        return partial.sum(dim=1).to(torch.bfloat16)

    for tokens in (65, 32, 1, 0, 49):
        context(inputs[:tokens], ids[:tokens], scores[:tokens], output=output[:tokens])
        expected = reference(tokens)
        torch.cuda.synchronize()
        torch.testing.assert_close(output[:tokens], expected, rtol=0.02, atol=0.001)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.graph(graph, stream=stream):
        context(inputs[:49], ids[:49], scores[:49], output=output[:49], stream=stream)
    with torch.cuda.stream(stream):
        inputs.neg_()
        for _ in range(10):
            graph.replay()
    stream.synchronize()
    torch.testing.assert_close(output[:49], reference(49), rtol=0.02, atol=0.001)
    torch.cuda.synchronize()
    del graph, context

    config_combine = _config(
        world_size=1,
        max_tokens=65,
        hidden=4096,
        intermediate=4608,
        num_experts=4,
        top_k=2,
        sm_margin=sm_count - 8,
        gate_up_clamp=0.125,
        weight_dtype="mxfp8",
        combine_route_weights=True,
    )
    context_combine = MegaMoE(config_combine, Communicator(bootstrap), fc1, sf1, fc2, sf2)

    def reference_combine(tokens):
        partial = torch.zeros((tokens, 2, 4096), device=device, dtype=torch.float32)
        for expert in range(4):
            rows, slots = torch.where(ids[:tokens] == expert)
            if rows.numel() == 0:
                continue
            gate, up = (inputs[rows].float() @ first[expert].T).chunk(2, dim=-1)
            gate = gate.clamp(max=0.125)
            up = up.clamp(-0.125, 0.125)
            hidden = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            partial[rows, slots] = (hidden.float() @ second[expert].T).to(torch.bfloat16).float() * scores[
                rows, slots, None
            ]
        return partial.sum(dim=1).to(torch.bfloat16)

    context_combine(inputs[:49], ids[:49], scores[:49], output=output[:49])
    torch.cuda.synchronize()
    torch.testing.assert_close(output[:49], reference_combine(49), rtol=0.02, atol=0.001)
    del context_combine


@pytest.mark.parametrize(
    "activation_dtype,activation_scale,hidden,intermediate,num_experts,top_k,tokens",
    [
        ("mxfp8", None, 4096, 5120, 4, 2, 33),
        ("mxfp8", None, 5120, 2688, 16, 14, 130),
        ("fp8_static", 0.25, 4096, 5120, 4, 2, 33),
    ],
)
def test_native_w4a8_combine_route_weights(
    activation_dtype, activation_scale, hidden, intermediate, num_experts, top_k, tokens
):
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires native MegaMoE on an SM100-family GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    config = _config(
        world_size=1,
        max_tokens=tokens,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        top_k=top_k,
        sm_margin=sm_count - 8,
        activation_dtype=activation_dtype,
        activation_scale=activation_scale,
        combine_route_weights=True,
    )
    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    torch.manual_seed(5179)
    weights = _weights(config, device)
    context = MegaMoE(config, Communicator(bootstrap), *weights)
    inputs = torch.randn((tokens, hidden), device=device, dtype=torch.bfloat16).mul_(0.125)
    base_ids = torch.arange(tokens, device=device, dtype=torch.int32).unsqueeze(1)
    ids = (base_ids + torch.arange(top_k, device=device, dtype=torch.int32).unsqueeze(0)).remainder(num_experts)
    ids = ids.contiguous()
    ids[::7, -1] = -1
    scores = torch.rand((tokens, top_k), device=device, dtype=torch.float32)
    scores[ids == -1] = float("nan")
    output = context(inputs, ids, scores, validate_routing=False)
    torch.cuda.synchronize()
    expected = _reference(config, inputs, ids, torch.where(ids >= 0, scores, 0.0), weights)
    torch.testing.assert_close(output, expected, rtol=0.05, atol=0.02)
    del context


@pytest.mark.parametrize("weight_dtype", ["mxfp4", "mxfp8"])
def test_native_compute_only_graph(weight_dtype):
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available
    from mscclpp.megamoe._quantization import quantize_mxfp8

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires native MegaMoE on an SM100-family GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    config = _config(
        world_size=1,
        max_tokens=32,
        hidden=4096,
        intermediate=4608,
        num_experts=4,
        top_k=2,
        sm_margin=sm_count - 8,
        weight_dtype=weight_dtype,
        compute_only=True,
    )
    assert config.compute_only is True
    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    torch.manual_seed(6101)
    weights = _weights(config, device)
    context = MegaMoE(config, Communicator(bootstrap), *weights)
    bf16_inputs = torch.randn((1, 32, 4096), device=device, dtype=torch.bfloat16).mul_(0.125)
    if config.is_w8a16:
        inputs, input_scales = bf16_inputs, None
    else:
        inputs, input_scales = quantize_mxfp8(bf16_inputs.float())
    ids = torch.arange(32, device=device, dtype=torch.int32).remainder(4)
    ids = torch.stack((ids, (ids + 1).remainder(4)), dim=1).unsqueeze(0).contiguous()
    scores = torch.rand((1, 32, 2), device=device, dtype=torch.float32)
    scores /= scores.sum(dim=-1, keepdim=True)
    output = torch.empty((1, 32, 2, 4096), device=device, dtype=torch.bfloat16)
    context(inputs, ids, scores, input_scales=input_scales, output=output)
    torch.cuda.synchronize()
    expected = _reference(config, bf16_inputs[0], ids[0], scores[0], weights)
    torch.testing.assert_close(output, expected, rtol=0.05, atol=0.02)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.graph(graph, stream=stream):
        context(inputs, ids, scores, input_scales=input_scales, output=output, stream=stream)
    with torch.cuda.stream(stream):
        output.zero_()
        for _ in range(3):
            graph.replay()
    stream.synchronize()
    torch.testing.assert_close(output, expected, rtol=0.05, atol=0.02)
    del graph, context


@pytest.mark.parametrize("alignment,dynamic", [(16, False), (32, False), (16, True)])
def test_native_w4a8_jit_tile_n192(tmp_path, alignment, dynamic):
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available
    from mscclpp.megamoe.jit import W4A8KernelConfig, compile_kernel

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires native MegaMoE on an SM100-family GPU")
    policy = W4A8KernelConfig(
        tile_n=192,
        load_stages=7,
        dispatch_chunk=2560,
        expert_major_tasks=True,
        balanced_token_tiles=True,
        balanced_token_alignment=alignment,
        offload_output_store=True,
        spread_cluster_scheduling=True,
        dynamic_scheduling=dynamic,
    )
    try:
        kernel = compile_kernel(policy, cache_dir=tmp_path)
    except FileNotFoundError as exc:
        pytest.skip(f"requires JIT toolchain/headers: {exc}")
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    # N192 splits 400 rows as 144 + 144 + 112 at alignment 16, versus 160 + 160 + 80 at alignment 32.
    config = _config(
        world_size=1,
        max_tokens=400,
        hidden=5120,
        intermediate=2688,
        num_experts=8,
        top_k=8,
        sm_margin=sm_count - 8,
    )
    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    torch.manual_seed(7331)
    weights = _weights(config, device)
    context = MegaMoE(config, Communicator(bootstrap), *weights, kernel=kernel)
    assert context.effective_kernel_config["tile_n"] == 192
    assert context.effective_kernel_config["load_stages"] == 7
    assert context.effective_kernel_config["dispatch_chunk"] == 2560
    assert context.effective_kernel_config["expert_major_tasks"] is True
    assert context.effective_kernel_config["balanced_token_tiles"] is True
    assert context.effective_kernel_config["balanced_token_alignment"] == alignment
    assert context.effective_kernel_config["offload_output_store"] is True
    assert context.effective_kernel_config["spread_cluster_scheduling"] is True
    assert context.effective_kernel_config["dynamic_scheduling"] is dynamic
    inputs = torch.randn((400, 5120), device=device, dtype=torch.bfloat16).mul_(0.125)
    ids = torch.arange(8, device=device, dtype=torch.int32).unsqueeze(0).expand(400, 8).contiguous()
    scores = torch.rand((400, 8), device=device, dtype=torch.float32)
    scores /= scores.sum(dim=-1, keepdim=True)
    output = torch.empty_like(inputs)
    for tokens in (400, 193, 192, 65, 1, 0):
        context(inputs[:tokens], ids[:tokens], scores[:tokens], output=output[:tokens])
        torch.cuda.synchronize()
        if tokens > 0:
            expected = _reference(config, inputs[:tokens], ids[:tokens], scores[:tokens], weights)
            torch.testing.assert_close(output[:tokens], expected, rtol=0.05, atol=0.02)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.graph(graph, stream=stream):
        context(inputs, ids, scores, output=output, stream=stream)
    with torch.cuda.stream(stream):
        output.zero_()
        for _ in range(3):
            graph.replay()
    stream.synchronize()
    expected_full = _reference(config, inputs, ids, scores, weights)
    torch.testing.assert_close(output, expected_full, rtol=0.05, atol=0.02)
    del graph, context


@pytest.mark.parametrize("bulk_reduce_combine", [False, True])
@pytest.mark.parametrize("tile_n,load_stages,activation_stages", [(256, 6, 0), (208, 7, 6)])
def test_native_w4a8_wide_tile_n_and_bulk_reduce_combine_option(
    tmp_path, tile_n, load_stages, activation_stages, bulk_reduce_combine
):
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available
    from mscclpp.megamoe.jit import W4A8KernelConfig, compile_kernel

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.version.hip
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires SM100-family CUDA GPU with native MegaMoE")
    policy = W4A8KernelConfig(
        tile_n=tile_n,
        load_stages=load_stages,
        activation_stages=activation_stages,
        dispatch_chunk=2048,
        dispatch_stages=2,
        balanced_token_tiles=True,
        offload_output_store=True,
        spread_cluster_scheduling=True,
        bulk_reduce_combine=bulk_reduce_combine,
    )
    try:
        kernel = compile_kernel(policy, cache_dir=tmp_path)
    except FileNotFoundError as exc:
        pytest.skip(f"requires JIT toolchain: {exc}")
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    # Use max_tokens=300 (< 512) to verify bulk_reduce_combine is controlled by the explicit policy option.
    config = _config(
        world_size=1,
        max_tokens=300,
        hidden=5120,
        intermediate=2688,
        num_experts=8,
        top_k=4,
        sm_margin=sm_count - 16,
    )
    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    torch.manual_seed(9101)
    weights = _weights(config, device)
    context = MegaMoE(config, Communicator(bootstrap), *weights, kernel=kernel)
    assert context.effective_kernel_config["tile_n"] == tile_n
    assert context.effective_kernel_config["activation_stages"] == (activation_stages or load_stages)
    assert context.effective_kernel_config["balanced_token_alignment"] == 16
    assert context.effective_kernel_config["bulk_reduce_combine"] is bulk_reduce_combine
    inputs = torch.randn((300, 5120), device=device, dtype=torch.bfloat16).mul_(0.125)
    base_ids = torch.arange(300, device=device, dtype=torch.int32).unsqueeze(1)
    ids = (base_ids + torch.arange(4, device=device, dtype=torch.int32).unsqueeze(0)).remainder(8).contiguous()
    scores = torch.rand((300, 4), device=device, dtype=torch.float32)
    scores /= scores.sum(dim=-1, keepdim=True)
    output = torch.empty_like(inputs)
    # Put one route per token on each of four experts so their final 16-column
    # accumulator chunk is exercised with one live row and with all 16 live.
    full = 240 if tile_n == 256 else tile_n
    concentrated = ids[:1].expand_as(ids).contiguous()
    for routes, sizes in ((ids, (300, 241, 240, 209, 208, 33, 1, 0)), (concentrated, (full - 15, full))):
        for tokens in sizes:
            context(inputs[:tokens], routes[:tokens], scores[:tokens], output=output[:tokens])
            torch.cuda.synchronize()
            if tokens > 0:
                expected = _reference(config, inputs[:tokens], routes[:tokens], scores[:tokens], weights)
                torch.testing.assert_close(output[:tokens], expected, rtol=0.05, atol=0.02)
    del context


@pytest.mark.parametrize(
    "tile_n,transform_stages,alignment,dynamic", [(160, 3, 32, False), (192, 2, 16, False), (192, 2, 16, True)]
)
def test_native_w8a16_jit_wide_tile_n_and_topk7(tmp_path, tile_n, transform_stages, alignment, dynamic):
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available
    from mscclpp.megamoe.jit import W8A16KernelConfig, compile_kernel

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.version.hip
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires native MegaMoE on an SM100-family GPU")
    policy = W8A16KernelConfig(
        tile_n=tile_n,
        load_stages=5,
        transform_stages=transform_stages,
        accum_stages=2,
        dispatch_chunk=2048,
        dispatch_stages=1,
        balanced_token_tiles=True,
        balanced_token_alignment=alignment,
        spread_cluster_scheduling=True,
        adaptive_cache_weights=True,
        expert_major_tasks=True,
        dynamic_scheduling=dynamic,
    )
    try:
        kernel = compile_kernel(policy, cache_dir=tmp_path)
    except FileNotFoundError as exc:
        pytest.skip(f"requires JIT toolchain: {exc}")
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    config = _config(
        world_size=1,
        max_tokens=220,
        hidden=4096,
        intermediate=4608,
        num_experts=8,
        top_k=7,
        sm_margin=sm_count - 16,
        weight_dtype="mxfp8",
    )
    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    torch.manual_seed(9207)
    weights = _weights(config, device)
    context = MegaMoE(config, Communicator(bootstrap), *weights, kernel=kernel)
    eff = context.effective_kernel_config
    assert (eff["tile_n"], eff["transform_stages"], eff["load_stages"], eff["dispatch_chunk"]) == (
        tile_n,
        transform_stages,
        5,
        2048,
    )
    assert eff["balanced_token_tiles"] is True and eff["spread_cluster_scheduling"] is True
    assert eff["balanced_token_alignment"] == alignment
    assert eff["dynamic_scheduling"] is dynamic
    assert eff["adaptive_cache_weights"] is True and eff["expert_major_tasks"] is True
    inputs = torch.randn((220, 4096), device=device, dtype=torch.bfloat16).mul_(0.125)
    base_ids = torch.arange(220, device=device, dtype=torch.int32).unsqueeze(1)
    ids = (base_ids + torch.arange(7, device=device, dtype=torch.int32).unsqueeze(0)).remainder(8).contiguous()
    scores = torch.rand((220, 7), device=device, dtype=torch.float32)
    scores /= scores.sum(dim=-1, keepdim=True)
    output = torch.empty_like(inputs)
    for tokens in (220, 193, 160, 97, 33, 1, 0):
        context(inputs[:tokens], ids[:tokens], scores[:tokens], output=output[:tokens])
        torch.cuda.synchronize()
        if tokens > 0:
            expected = _reference(config, inputs[:tokens], ids[:tokens], scores[:tokens], weights)
            torch.testing.assert_close(output[:tokens], expected, rtol=0.05, atol=0.02)
    if dynamic:
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.graph(graph, stream=stream):
            context(inputs, ids, scores, output=output, stream=stream)
        with torch.cuda.stream(stream):
            original_ids = ids.clone()
            for active in (220, 0, 1, 220):
                ids[:active].copy_(original_ids[:active])
                ids[active:] = -1
                graph.replay()
                expected = _reference(config, inputs, ids, scores, weights)
                torch.testing.assert_close(output, expected, rtol=0.05, atol=0.02)
        del graph
    del context


@pytest.mark.parametrize("weight_dtype", ["mxfp4", "mxfp8"])
def test_native_update_weights_preserves_cuda_graph(weight_dtype):
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires native MegaMoE on an SM100-family GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    config = _config(
        world_size=1,
        max_tokens=32,
        hidden=4096,
        intermediate=4608,
        num_experts=4,
        top_k=2,
        sm_margin=sm_count - 8,
        weight_dtype=weight_dtype,
    )
    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    torch.manual_seed(8101)
    weights_a = _weights(config, device)
    torch.manual_seed(8202)
    weights_b = _weights(config, device)
    context = MegaMoE(config, Communicator(bootstrap), *weights_a)
    inputs = torch.randn((32, 4096), device=device, dtype=torch.bfloat16).mul_(0.125)
    ids = torch.arange(32, device=device, dtype=torch.int32).remainder(4)
    ids = torch.stack((ids, (ids + 1).remainder(4)), dim=1).contiguous()
    scores = torch.rand((32, 2), device=device, dtype=torch.float32)
    scores /= scores.sum(dim=-1, keepdim=True)
    output = torch.empty_like(inputs)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.graph(graph, stream=stream):
        context(inputs, ids, scores, output=output, stream=stream)

    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    expected_a = _reference(config, inputs, ids, scores, weights_a)
    torch.testing.assert_close(output, expected_a, rtol=0.05, atol=0.02)

    # Update weights in-place and replay the same graph without recapturing.
    context.update_weights(*weights_b, stream=stream)
    with torch.cuda.stream(stream):
        output.zero_()
        graph.replay()
    stream.synchronize()
    expected_b = _reference(config, inputs, ids, scores, weights_b)
    torch.testing.assert_close(output, expected_b, rtol=0.05, atol=0.02)
    del graph, context


@pytest.mark.parametrize("weight_dtype", ["mxfp4", "mxfp8"])
def test_native_weight_views_in_place_migration_and_cuda_graph(weight_dtype):
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires native MegaMoE on an SM100-family GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    config = _config(
        world_size=1,
        max_tokens=32,
        hidden=4096,
        intermediate=4608,
        num_experts=4,
        top_k=2,
        sm_margin=sm_count - 8,
        weight_dtype=weight_dtype,
    )
    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    torch.manual_seed(8303)
    weights = _weights(config, device)
    context = MegaMoE(config, Communicator(bootstrap), *weights)

    views = context.weight_views()
    assert len(views) == 4
    vpb = 2 if weight_dtype == "mxfp4" else 1
    expected_cols = (
        2 * config.intermediate * config.hidden // vpb,
        2 * config.intermediate * (config.hidden // 32),
        config.hidden * config.intermediate // vpb,
        config.hidden * (config.intermediate // 32),
    )
    for view, cols in zip(views, expected_cols, strict=True):
        assert view.device == device
        assert view.dtype == torch.uint8
        assert view.is_contiguous()
        assert view.shape == (config.local_experts, cols)

    # Aliasing internal packed weight buffers as update_weights sources must be rejected.
    aliased_sources = tuple(v.view(w.dtype).view(w.shape) for v, w in zip(views, weights, strict=True))
    with pytest.raises(ValueError, match="alias"):
        context.update_weights(*aliased_sources)

    inputs = torch.randn((32, 4096), device=device, dtype=torch.bfloat16).mul_(0.125)
    ids = torch.arange(32, device=device, dtype=torch.int32).remainder(4)
    ids = torch.stack((ids, (ids + 1).remainder(4)), dim=1).contiguous()
    scores = torch.rand((32, 2), device=device, dtype=torch.float32)
    scores /= scores.sum(dim=-1, keepdim=True)
    output = torch.empty_like(inputs)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.graph(graph, stream=stream):
        context(inputs, ids, scores, output=output, stream=stream)

    # Simulate EPLB in-place expert permutation & replication directly on packed views:
    # new physical slots [0, 1, 2, 3] <- old slots [0, 3, 0, 1] (expert 0 duplicated, 1 & 3 moved).
    mapping = [0, 3, 0, 1]
    with torch.cuda.stream(stream):
        for view in views:
            snapshot = view.clone()
            for dst_slot, src_slot in enumerate(mapping):
                view[dst_slot].copy_(snapshot[src_slot])
        output.zero_()
        graph.replay()
    stream.synchronize()

    migrated_weights = tuple(w[mapping].contiguous() for w in weights)
    expected = _reference(config, inputs, ids, scores, migrated_weights)
    torch.testing.assert_close(output, expected, rtol=0.05, atol=0.02)

    # Views keep the underlying context alive even after dropping the Python MegaMoE handle.
    slice_ref = views[0][0]
    del graph, context, views
    assert slice_ref.numel() == expected_cols[0]
    _ = int(slice_ref[:16].sum().item())


def test_native_w4a8_swiglu_bf16_round_and_mxfp8_quant_fast_math(tmp_path):
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available
    from mscclpp.megamoe.jit import W4A8KernelConfig, compile_kernel

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.version.hip
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires SM100-family CUDA GPU with native MegaMoE")
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    hidden, intermediate, experts, top_k = 4096, 4352, 2, 2

    def make_cfg(**overrides):
        return _config(
            world_size=1,
            max_tokens=16,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=experts,
            top_k=top_k,
            sm_margin=sm_count - 8,
            combine_route_weights=True,
            **overrides,
        )

    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    comm = Communicator(bootstrap)
    ids = torch.tensor([[0, 1]] * 8, dtype=torch.int32, device=device)
    scores = torch.full((8, 2), 0.5, dtype=torch.float32, device=device)

    # 1. Subnormal FP4 weight packing: E2M1 +-0.5 at E8M0 scale code 1 becomes signed zero when
    # mxfp8_quant_fast_math=True, while scale != 1 and magnitude != 0.5 stay intact.
    fc1_pack = torch.zeros((experts, 2 * intermediate, hidden // 2), dtype=torch.uint8, device=device)
    fc1_spack = torch.full((experts, 2 * intermediate, hidden // 32), 127, dtype=torch.uint8, device=device)
    fc2_pack = torch.zeros((experts, hidden, intermediate // 2), dtype=torch.uint8, device=device)
    fc2_spack = torch.full((experts, hidden, intermediate // 32), 127, dtype=torch.uint8, device=device)
    fc1_pack[:, 0, 0] = 0x91  # low=+0.5, high=-0.5 at scale=1 -> cleared to 0x80
    fc1_pack[:, 0, 1] = 0x21  # low=+0.5, high=+1.0 at scale=1 -> cleared to 0x20
    fc1_spack[:, 0, 0] = 1
    fc1_pack[:, 0, 16] = 0x91  # scale=2 -> untouched (0x91)
    fc1_spack[:, 0, 1] = 2
    fc1_pack[:, intermediate, 0] = 0x02  # up[0] = 1.0 at scale=127 (for end-to-end forward check)
    fc2_pack[:, 0, 0] = 0x19  # low=-0.5, high=+0.5 at scale=1 -> cleared to 0x08
    fc2_spack[:, 0, 0] = 1
    fc2_pack[:, 1, 0] = 0x02  # out[1] reads hidden[0] with 1.0 at scale=127
    ctx_fast = MegaMoE(
        make_cfg(swiglu_bf16_round=True, mxfp8_quant_fast_math=True), comm, fc1_pack, fc1_spack, fc2_pack, fc2_spack
    )
    ctx_exact = MegaMoE(
        make_cfg(swiglu_bf16_round=True, mxfp8_quant_fast_math=False), comm, fc1_pack, fc1_spack, fc2_pack, fc2_spack
    )
    assert int(ctx_fast.weight_views()[0][0, 0].item()) == 0x80
    assert int(ctx_fast.weight_views()[0][0, 1].item()) == 0x20
    assert int(ctx_fast.weight_views()[0][0, 16].item()) == 0x91
    assert int(ctx_fast.weight_views()[2][0, 0].item()) == 0x08
    assert int(ctx_exact.weight_views()[0][0, 0].item()) == 0x91
    assert int(ctx_exact.weight_views()[2][0, 0].item()) == 0x19
    x_huge = torch.zeros((8, hidden), dtype=torch.bfloat16, device=device)
    x_huge[:, 0] = 2.0**120  # 0.5 * 2^-126 * 2^120 = 2^-7 (normal) vs cleared 0.0
    out_fast_pack = ctx_fast(x_huge, ids, scores)
    out_exact_pack = ctx_exact(x_huge, ids, scores)
    torch.cuda.synchronize()
    assert (out_fast_pack[:, 1] == 0).all()
    assert (out_exact_pack[:, 1] != 0).all()
    del ctx_fast, ctx_exact

    # 2. Scale-254 +Inf -> NaN (inverse=0) under mxfp8_quant_fast_math=True vs non-NaN under exact.
    fc1_unit = torch.zeros((experts, 2 * intermediate, hidden // 2), dtype=torch.uint8, device=device)
    fc1_sunit = torch.full((experts, 2 * intermediate, hidden // 32), 127, dtype=torch.uint8, device=device)
    fc2_unit = torch.zeros((experts, hidden, intermediate // 2), dtype=torch.uint8, device=device)
    fc2_sunit = torch.full((experts, hidden, intermediate // 32), 127, dtype=torch.uint8, device=device)
    fc1_unit[:, 0, 0] = 0x02
    fc1_unit[:, intermediate, 0] = 0x02
    fc2_unit[:, 0, 0] = 0x02
    ctx_fast = MegaMoE(
        make_cfg(swiglu_bf16_round=True, mxfp8_quant_fast_math=True), comm, fc1_unit, fc1_sunit, fc2_unit, fc2_sunit
    )
    ctx_exact = MegaMoE(
        make_cfg(swiglu_bf16_round=False, mxfp8_quant_fast_math=False), comm, fc1_unit, fc1_sunit, fc2_unit, fc2_sunit
    )
    x_inf = torch.zeros((8, hidden), dtype=torch.bfloat16, device=device)
    x_inf[:, 0] = float("inf")
    out_fast_inf = ctx_fast(x_inf, ids, scores)
    out_exact_inf = ctx_exact(x_inf, ids, scores)
    torch.cuda.synchronize()
    assert torch.isnan(out_fast_inf[:, 0]).all()
    assert not torch.isnan(out_exact_inf[:, 0]).any()
    del ctx_fast, ctx_exact

    # 3. Subnormal FTZ: 2^-133 is flushed to 0 under mxfp8_quant_fast_math=True while 2^-126 survives.
    fc1_sub = torch.zeros_like(fc1_unit)
    fc1_ssub = torch.full_like(fc1_sunit, 254)
    fc1_sub[:, 0, 0] = 0x02  # gate[0] reads col 0 (2^-133)
    fc1_sub[:, intermediate, 1] = 0x02  # up[0] reads col 2 (2^-126)
    fc1_sub[:, 1, 1] = 0x02  # gate[1] reads col 2 (2^-126)
    fc1_sub[:, intermediate + 1, 1] = 0x02  # up[1] reads col 2 (2^-126)
    fc2_sub = torch.zeros_like(fc2_unit)
    fc2_sub[:, 0, 0] = 0x02
    fc2_sub[:, 1, 0] = 0x20
    ctx_fast = MegaMoE(
        make_cfg(swiglu_bf16_round=True, mxfp8_quant_fast_math=True), comm, fc1_sub, fc1_ssub, fc2_sub, fc2_sunit
    )
    ctx_exact = MegaMoE(
        make_cfg(swiglu_bf16_round=True, mxfp8_quant_fast_math=False), comm, fc1_sub, fc1_ssub, fc2_sub, fc2_sunit
    )
    x_sub = torch.zeros((8, hidden), dtype=torch.bfloat16, device=device)
    x_sub[:, 0] = 2.0**-133
    x_sub[:, 2] = 2.0**-126
    out_fast_sub = ctx_fast(x_sub, ids, scores)
    out_exact_sub = ctx_exact(x_sub, ids, scores)
    torch.cuda.synchronize()
    assert (out_fast_sub[:, 0] == 0).all() and (out_fast_sub[:, 1] != 0).all()
    assert (out_exact_sub[:, 0] != 0).all()
    del ctx_fast, ctx_exact

    # 4. Non-FTZ rcp.approx.f32 in swiglu_bf16_round=True preserves subnormal sigmoid for gate=-88.5.
    fc1_rcp = torch.zeros_like(fc1_unit)
    fc1_rcp[:, 0, 0] = 0x02  # gate[0] reads col 0 (-88.5)
    fc1_rcp[:, intermediate, 16] = 0x02  # up[0] reads col 32 (2^120)
    ctx_round = MegaMoE(
        make_cfg(swiglu_bf16_round=True, mxfp8_quant_fast_math=True), comm, fc1_rcp, fc1_sunit, fc2_unit, fc2_sunit
    )
    ctx_ftz = MegaMoE(
        make_cfg(swiglu_bf16_round=False, mxfp8_quant_fast_math=True), comm, fc1_rcp, fc1_sunit, fc2_unit, fc2_sunit
    )
    x_rcp = torch.zeros((8, hidden), dtype=torch.bfloat16, device=device)
    x_rcp[:, 0] = -88.5
    x_rcp[:, 32] = 2.0**120
    out_round = ctx_round(x_rcp, ids, scores)
    out_ftz = ctx_ftz(x_rcp, ids, scores)
    torch.cuda.synchronize()
    assert (out_round[:, 0] < -0.1).all() and torch.isfinite(out_round[:, 0]).all()
    assert (out_ftz[:, 0] == 0).all()
    del ctx_round, ctx_ftz

    # 5. Normal workload + CUDA Graph + JIT module ABI parity with both flags enabled.
    cfg_jit = make_cfg(swiglu_bf16_round=True, mxfp8_quant_fast_math=True)
    torch.manual_seed(9101)
    weights = _weights(cfg_jit, device)
    x = torch.randn((16, hidden), device=device, dtype=torch.bfloat16).mul_(0.125)
    ids_full = torch.tensor([[0, 1]] * 16, dtype=torch.int32, device=device)
    scores_full = torch.rand((16, 2), device=device, dtype=torch.float32)
    scores_full /= scores_full.sum(dim=-1, keepdim=True)
    ctx_builtin = MegaMoE(cfg_jit, comm, *weights)
    out_builtin = ctx_builtin(x, ids_full, scores_full)
    torch.cuda.synchronize()
    expected = _reference(cfg_jit, x, ids_full, scores_full, weights)
    torch.testing.assert_close(out_builtin, expected, rtol=0.05, atol=0.02)

    try:
        kernel = compile_kernel(W4A8KernelConfig(load_stages=7), cache_dir=tmp_path)
    except FileNotFoundError:
        del ctx_builtin
        return
    ctx_jit = MegaMoE(cfg_jit, comm, *weights, kernel=kernel)
    out_jit = torch.empty_like(out_builtin)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.graph(graph, stream=stream):
        ctx_jit(x, ids_full, scores_full, output=out_jit, stream=stream)
    with torch.cuda.stream(stream):
        out_jit.zero_()
        graph.replay()
    stream.synchronize()
    assert torch.equal(out_jit.view(torch.uint16), out_builtin.view(torch.uint16))
    del graph, ctx_jit, ctx_builtin


def test_native_w8a16_swiglu_bf16_round(tmp_path):
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available
    from mscclpp.megamoe.jit import W8A16KernelConfig, compile_kernel

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.version.hip
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires SM100-family CUDA GPU with native MegaMoE")
    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    hidden, intermediate, experts, top_k = 4096, 4352, 2, 2

    def make_cfg(**overrides):
        return _config(
            world_size=1,
            max_tokens=16,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=experts,
            top_k=top_k,
            sm_margin=sm_count - 8,
            weight_dtype="mxfp8",
            combine_route_weights=True,
            **overrides,
        )

    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    comm = Communicator(bootstrap)
    ids = torch.tensor([[0, 1]] * 8, dtype=torch.int32, device=device)
    scores = torch.full((8, 2), 0.5, dtype=torch.float32, device=device)
    one_fp8 = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=device)

    # 1. FC1 FTZ epilogue: 1.5 * 2^-127 (FP32 subnormal) flushes to 0 instead of rounding up to BF16 2^-126.
    fc1_t1 = torch.zeros((experts, 2 * intermediate, hidden), dtype=torch.float8_e4m3fn, device=device)
    sf1_t1 = torch.full((experts, 2 * intermediate, hidden // 32), 127, dtype=torch.uint8, device=device)
    fc2_t1 = torch.zeros((experts, hidden, intermediate), dtype=torch.float8_e4m3fn, device=device)
    sf2_t1 = torch.full((experts, hidden, intermediate // 32), 127, dtype=torch.uint8, device=device)
    fc1_t1[:, 0, 64] = one_fp8
    fc1_t1[:, intermediate, 0] = one_fp8
    sf1_t1[:, intermediate, 0] = 7
    fc1_t1[:, intermediate, 32] = one_fp8
    sf1_t1[:, intermediate, 1] = 7
    fc2_t1[:, 0, 0] = one_fp8
    sf2_t1[:, 0, 0] = 250
    ctx_on = MegaMoE(make_cfg(swiglu_bf16_round=True), comm, fc1_t1, sf1_t1, fc2_t1, sf2_t1)
    ctx_off = MegaMoE(make_cfg(swiglu_bf16_round=False), comm, fc1_t1, sf1_t1, fc2_t1, sf2_t1)
    x_t1 = torch.zeros((8, hidden), dtype=torch.bfloat16, device=device)
    x_t1[:, 0] = 2.0**-7
    x_t1[:, 32] = 2.0**-8
    x_t1[:, 64] = 2.0
    out_on = ctx_on(x_t1, ids, scores)
    out_off = ctx_off(x_t1, ids, scores)
    torch.cuda.synchronize()
    assert (out_on[:, 0] == 0).all()
    assert (out_off[:, 0] != 0).all()
    del ctx_on, ctx_off

    # 2. FC2 FTZ epilogue: 1.5 * 2^-127 (FP32 subnormal) flushes to 0 instead of rounding up to BF16 2^-126.
    fc1_t2 = torch.zeros_like(fc1_t1)
    sf1_t2 = torch.full_like(sf1_t1, 127)
    fc2_t2 = torch.zeros_like(fc2_t1)
    sf2_t2 = torch.full_like(sf2_t1, 127)
    fc1_t2[:, 0, 0] = one_fp8
    fc1_t2[:, intermediate, 1] = one_fp8
    fc1_t2[:, 32, 0] = one_fp8
    fc1_t2[:, intermediate + 32, 2] = one_fp8
    fc2_t2[:, 0, 0] = one_fp8
    sf2_t2[:, 0, 0] = 7
    fc2_t2[:, 0, 32] = one_fp8
    sf2_t2[:, 0, 1] = 7
    ctx_on = MegaMoE(make_cfg(swiglu_bf16_round=True), comm, fc1_t2, sf1_t2, fc2_t2, sf2_t2)
    ctx_off = MegaMoE(make_cfg(swiglu_bf16_round=False), comm, fc1_t2, sf1_t2, fc2_t2, sf2_t2)
    x_t2 = torch.zeros((8, hidden), dtype=torch.bfloat16, device=device)
    x_t2[:, 0] = 64.0
    x_t2[:, 1] = 2.0**-13
    x_t2[:, 2] = 2.0**-14
    out_on = ctx_on(x_t2, ids, scores)
    out_off = ctx_off(x_t2, ids, scores)
    torch.cuda.synchronize()
    assert (out_on[:, 0] == 0).all()
    assert (out_off[:, 0] != 0).all()
    del ctx_on, ctx_off

    # 3. Non-FTZ ex2 + div.full preserves subnormal sigmoid for gate=-88.5.
    fc1_div = torch.zeros_like(fc1_t1)
    sf1_div = torch.full_like(sf1_t1, 127)
    fc2_div = torch.zeros_like(fc2_t1)
    sf2_div = torch.full_like(sf2_t1, 127)
    fc1_div[:, 0, 0] = one_fp8
    fc1_div[:, intermediate, 1] = one_fp8
    fc2_div[:, 0, 0] = one_fp8
    ctx_on = MegaMoE(make_cfg(swiglu_bf16_round=True), comm, fc1_div, sf1_div, fc2_div, sf2_div)
    ctx_off = MegaMoE(make_cfg(swiglu_bf16_round=False), comm, fc1_div, sf1_div, fc2_div, sf2_div)
    x_div = torch.zeros((8, hidden), dtype=torch.bfloat16, device=device)
    x_div[:, 0] = -88.5
    x_div[:, 1] = 2.0**120
    out_on = ctx_on(x_div, ids, scores)
    out_off = ctx_off(x_div, ids, scores)
    torch.cuda.synchronize()
    assert (out_on[:, 0] < -0.1).all() and torch.isfinite(out_on[:, 0]).all()
    assert (out_off[:, 0] == 0).all()
    del ctx_on, ctx_off

    # 4. Normal workload + CUDA Graph + W8A16 JIT module ABI parity.
    cfg_jit = make_cfg(swiglu_bf16_round=True)
    torch.manual_seed(9202)
    weights = _weights(cfg_jit, device)
    x = torch.randn((16, hidden), device=device, dtype=torch.bfloat16).mul_(0.125)
    ids_full = torch.tensor([[0, 1]] * 16, dtype=torch.int32, device=device)
    scores_full = torch.rand((16, 2), device=device, dtype=torch.float32)
    scores_full /= scores_full.sum(dim=-1, keepdim=True)
    ctx_builtin = MegaMoE(cfg_jit, comm, *weights)
    out_builtin = ctx_builtin(x, ids_full, scores_full)
    torch.cuda.synchronize()
    expected = _reference(cfg_jit, x, ids_full, scores_full, weights)
    torch.testing.assert_close(out_builtin, expected, rtol=0.02, atol=0.002)

    try:
        kernel = compile_kernel(W8A16KernelConfig(load_stages=4), cache_dir=tmp_path)
    except FileNotFoundError:
        del ctx_builtin
        return
    ctx_jit = MegaMoE(cfg_jit, comm, *weights, kernel=kernel)
    out_jit = torch.empty_like(out_builtin)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.graph(graph, stream=stream):
        ctx_jit(x, ids_full, scores_full, output=out_jit, stream=stream)
    with torch.cuda.stream(stream):
        out_jit.zero_()
        graph.replay()
    stream.synchronize()
    assert torch.equal(out_jit.view(torch.uint16), out_builtin.view(torch.uint16))
    del graph, ctx_jit, ctx_builtin


def test_perfetto_scheduler_warp():
    from mscclpp.megamoe.trace import warp_role_name

    assert warp_role_name(7) == "Scheduler / reserved"
    assert warp_role_name(7, kernel_kind="w8") == "Scheduler / reserved"
    assert warp_role_name(7, epilogue_warps=8) == "Epilogue 7"
    assert warp_role_name(11, epilogue_warps=8) == "Scheduler / reserved"


def test_perfetto_trace_export_and_phase_enum_parity(tmp_path):
    import gzip
    import json
    from pathlib import Path
    import re
    import numpy as np

    from mscclpp.megamoe.trace import (
        COUNT_FLAG,
        EVENT_DTYPE,
        TOTAL_FLAG,
        TRACE_PHASES,
        TRACE_TRACKS,
        to_perfetto_trace,
        write_perfetto_trace,
    )

    header = Path(__file__).parents[2] / "src/ext/megamoe/include/megamoe_trace.cuh"
    if header.is_file():
        match = re.search(r"enum class KernelTracePhase\s*:\s*uint32_t\s*\{([^}]+)\}", header.read_text())
        assert match is not None
        cpp_phases = tuple(item.strip() for item in match.group(1).split(",") if item.strip())
        assert TRACE_PHASES == cpp_phases

    events = np.zeros((TRACE_TRACKS, 16), dtype=EVENT_DTYPE)
    counts = np.zeros((TRACE_TRACKS,), dtype=np.uint32)
    # Track 4 (CTA 0, Warp 4 = MMA): MmaFc1 containing nested AccumulatorFree + two LoadAcquire-style totals + count.
    mma_idx = TRACE_PHASES.index("MmaFc1")
    acc_idx = TRACE_PHASES.index("AccumulatorFree")
    wait_idx = TRACE_PHASES.index("MmaInputWait")
    ready_idx = TRACE_PHASES.index("InputReadyAtEntry")
    events[4, 0] = (1_000_000, mma_idx * 2, 7)
    events[4, 1] = (1_001_000, acc_idx * 2, 0)
    events[4, 2] = (1_002_500, acc_idx * 2 + 1, 0)
    events[4, 3] = (400, TOTAL_FLAG | wait_idx, 4)
    events[4, 4] = (600, TOTAL_FLAG | wait_idx, 4)
    events[4, 5] = (6, COUNT_FLAG | ready_idx, 8)
    events[4, 6] = (1_010_000, mma_idx * 2 + 1, 0)
    counts[4] = 7

    trace = to_perfetto_trace(events, counts, rank=0)
    slices = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert [e["name"] for e in slices] == ["AccumulatorFree", "MmaFc1"]
    mma = slices[1]
    assert mma["ts"] == 0.0 and mma["dur"] == 10.0
    assert mma["args"]["payload"] == 7
    assert mma["args"]["MmaInputWait_us"] == 1.0
    assert mma["args"]["MmaInputWait_count"] == 8
    assert mma["args"]["InputReadyAtEntry"] == "6/8"
    assert mma["args"]["InputReadyAtEntry_pct"] == 75.0

    gz_path = write_perfetto_trace(trace, tmp_path / "trace.json.gz")
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        assert json.load(fh) == trace


def test_native_w4a8_jit_perfetto_trace(tmp_path, monkeypatch):
    import json
    from mscclpp import Communicator, TcpBootstrap
    from mscclpp.megamoe import MegaMoE, is_available
    from mscclpp.megamoe.jit import W4A8KernelConfig, compile_kernel
    from mscclpp.megamoe.trace import TraceRecorder, to_perfetto_trace, write_perfetto_trace

    torch = pytest.importorskip("torch")
    if (
        not is_available()
        or not torch.cuda.is_available()
        or torch.version.hip
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7))
    ):
        pytest.skip("requires SM100-family CUDA GPU with native MegaMoE")

    monkeypatch.setenv("NVCC_APPEND_FLAGS", "-DMSCCLPP_MEGAMOE_TRACE=1")
    policy = W4A8KernelConfig(load_stages=7)
    try:
        kernel = compile_kernel(policy, cache_dir=tmp_path)
    except FileNotFoundError as exc:
        pytest.skip(f"requires JIT toolchain: {exc}")

    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    config = MegaMoEConfig(
        rank=0,
        world_size=1,
        max_tokens=64,
        hidden=4096,
        intermediate=4608,
        num_experts=4,
        top_k=2,
        sm_margin=sm_count - 4,
    )
    bootstrap = TcpBootstrap.create(0, 1)
    bootstrap.initialize(TcpBootstrap.create_unique_id())
    torch.manual_seed(9101)
    weights = _weights(config, device)
    context = MegaMoE(config, Communicator(bootstrap), *weights, kernel=kernel)
    inputs = torch.randn((64, 4096), device=device, dtype=torch.bfloat16).mul_(0.125)
    ids = torch.arange(64, device=device, dtype=torch.int32).remainder(4)
    ids = torch.stack((ids, (ids + 1).remainder(4)), dim=1).contiguous()
    scores = torch.full((64, 2), 0.5, device=device, dtype=torch.float32)
    output = torch.empty_like(inputs)
    stream = torch.cuda.Stream(device=device)

    recorder = TraceRecorder(kernel.path, kernel_kind="w4")
    recorder.reset()
    context(inputs, ids, scores, output=output, stream=stream)
    stream.synchronize()
    events, counts = recorder.read()

    eff = context.effective_kernel_config
    trace = to_perfetto_trace(
        events,
        counts,
        rank=0,
        kernel_kind="w4",
        epilogue_warps=eff["epilogue_warps"],
        load_warps=eff["load_warps"],
        dispatch_warps=eff["dispatch_warps"],
        num_warps=eff["num_warps"],
    )
    out_path = write_perfetto_trace(trace, tmp_path / "w4_trace.json")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    slices = [e for e in loaded["traceEvents"] if e["ph"] == "X"]
    names = {e["name"] for e in slices}
    assert {"Routing", "Dispatch", "LoadFc1", "MmaFc1", "MmaFc2", "EpilogueReady"} <= names
    mma_slices = [e for e in slices if e["name"] == "MmaFc1"]
    assert any("MmaInputWait_us" in e["args"] and "InputReadyAtEntry_pct" in e["args"] for e in mma_slices)
