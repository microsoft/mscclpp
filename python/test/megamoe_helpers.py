# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Shared synthetic weight and Torch reference helpers for MegaMoE tests."""

from __future__ import annotations


def make_weights(config, device):
    import torch
    from mscclpp.megamoe._quantization import quantize_mxfp4, quantize_mxfp8

    tensors = []
    for m, k in ((2 * config.intermediate, config.hidden), (config.hidden, config.intermediate)):
        values = torch.empty(
            (config.local_experts, m, k if config.is_w8a16 else k // 2),
            dtype=torch.float8_e4m3fn if config.is_w8a16 else torch.uint8,
            device=device,
        )
        scales = torch.empty((config.local_experts, m, k // 32), dtype=torch.uint8, device=device)
        for expert in range(config.local_experts):
            source = torch.randn((m, k), dtype=torch.float32, device=device) / k**0.5
            quantized, scale = quantize_mxfp8(source) if config.is_w8a16 else quantize_mxfp4(source)
            values[expert].copy_(quantized)
            scales[expert].copy_(scale)
        tensors.extend((values, scales))
    return tensors


def reference_output(config, inputs, ids, scores, weights):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as functional
    from mscclpp.megamoe._quantization import (
        dequantize_mxfp4,
        dequantize_mxfp8,
        quantize_fp8_static,
        quantize_mxfp8,
    )

    def gather(tensor):
        if config.world_size == 1:
            return tensor, 0
        host = tensor.cpu()
        gathered = [None] * config.world_size
        dist.all_gather_object(gathered, host)
        offset = sum(item.shape[0] for item in gathered[: config.rank])
        return torch.cat(gathered).to(inputs.device), offset

    (all_inputs, first_token), (all_ids, _), (all_scores, _) = gather(inputs), gather(ids), gather(scores)
    partial = torch.zeros((all_inputs.shape[0], config.top_k, config.hidden), device=inputs.device, dtype=torch.float32)
    fc1, fc1_scale, fc2, fc2_scale = weights
    for expert in range(config.local_experts):
        token, slot = torch.where(all_ids == config.rank * config.local_experts + expert)
        if not token.numel():
            continue
        if config.is_w8a16:
            first = dequantize_mxfp8(fc1[expert], fc1_scale[expert], dtype=torch.bfloat16).float()
            second = dequantize_mxfp8(fc2[expert], fc2_scale[expert], dtype=torch.bfloat16).float()
            gate, up = (all_inputs[token].float() @ first.T).chunk(2, dim=-1)
            if config.gate_up_clamp >= 0:
                gate = gate.clamp(max=config.gate_up_clamp)
                up = up.clamp(-config.gate_up_clamp, config.gate_up_clamp)
            if config.combine_route_weights:
                hidden = (functional.silu(gate) * up).to(torch.bfloat16)
                partial[token, slot] = (hidden.float() @ second.T).to(torch.bfloat16).float() * all_scores[
                    token, slot, None
                ]
            else:
                hidden = (functional.silu(gate) * up * all_scores[token, slot, None]).to(torch.bfloat16)
                partial[token, slot] = (hidden.float() @ second.T).to(torch.bfloat16).float()
            continue
        first = dequantize_mxfp4(fc1[expert], fc1_scale[expert], dtype=torch.float32)
        second = dequantize_mxfp4(fc2[expert], fc2_scale[expert], dtype=torch.float32)
        if config.is_static_fp8:
            expert_input = quantize_fp8_static(all_inputs[token].float(), config.activation_scale).float()
            gate, up = ((expert_input @ first.T) * config.activation_scale).chunk(2, dim=-1)
        else:
            expert_input = dequantize_mxfp8(*quantize_mxfp8(all_inputs[token].float()), dtype=torch.float32)
            gate, up = (expert_input @ first.T).chunk(2, dim=-1)
        if config.gate_up_clamp >= 0:
            gate = gate.clamp(max=config.gate_up_clamp)
            up = up.clamp(-config.gate_up_clamp, config.gate_up_clamp)
        hidden = functional.silu(gate) * up
        if config.is_static_fp8:
            hidden = quantize_fp8_static(hidden, config.activation_scale).float()
            if config.combine_route_weights:
                result = hidden @ second.T
                partial[token, slot] = quantize_fp8_static(result, 1.0).float() * all_scores[token, slot, None]
            else:
                result = (hidden @ second.T) * all_scores[token, slot, None]
                partial[token, slot] = quantize_fp8_static(result, 1.0).float()
        else:
            hidden = dequantize_mxfp8(*quantize_mxfp8(hidden), dtype=torch.float32)
            if config.combine_route_weights:
                result = hidden @ second.T
                partial[token, slot] = result.to(torch.bfloat16).float() * all_scores[token, slot, None]
            else:
                result = (hidden @ second.T) * all_scores[token, slot, None]
                partial[token, slot] = result.to(torch.bfloat16).float()
    if config.compute_only:
        if config.is_static_fp8:
            partial = partial * config.activation_scale
        return partial.view(config.world_size, -1, config.top_k, config.hidden).to(inputs.device, torch.bfloat16)
    host_partial = partial.cpu()
    if config.world_size > 1:
        dist.all_reduce(host_partial)
    local_sum = host_partial[first_token : first_token + inputs.shape[0]].sum(dim=1)
    if config.is_static_fp8:
        local_sum = local_sum * config.activation_scale
    return local_sum.to(inputs.device, torch.bfloat16)
