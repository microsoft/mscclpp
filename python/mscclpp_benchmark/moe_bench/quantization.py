# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""CPU/CUDA reference conversions for the EP MXFP8 wire format."""

from __future__ import annotations

import torch


def _check_shape(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.layout != torch.strided:
        raise ValueError(f"{name} must have a strided layout")
    if tensor.ndim < 2 or tensor.shape[-1] == 0 or tensor.shape[-1] % 32:
        raise ValueError(f"{name} must have at least two dimensions and a positive hidden size divisible by 32")


@torch.no_grad()
def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous E4M3 payload and uint8 E8M0 scales per 32 values.

    Accepts finite BF16, FP16, or FP32 tensors, including noncontiguous views.
    Leading dimensions are preserved. Scale selection matches the native EP
    quantizer: zero blocks use byte 127, and nonzero scales are clamped to
    bytes 1..254. Subnormal values can underflow during E4M3 conversion.

    This is an untimed reference, not a fused kernel. Finiteness validation
    synchronizes CUDA inputs, so call it outside graph capture and timing loops.
    """
    _check_shape(x, "x")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("x must have dtype bfloat16, float16, or float32")
    if not torch.isfinite(x).all().item():
        raise ValueError("x must contain only finite values")
    blocks = x.float().reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    maximum = blocks.abs().amax(dim=-1)
    bits = maximum.view(torch.int32)
    # 448 = 1.75 * 2**8; compare the significand without log2 rounding.
    scale = ((bits >> 23) & 0xFF) - 8 + ((bits & 0x7FFFFF) > 0x600000).to(torch.int32)
    scale = torch.where(maximum == 0, 127, scale.clamp(1, 254)).to(torch.uint8)
    values = torch.ldexp(blocks, (127 - scale.to(torch.int32)).unsqueeze(-1))
    return values.to(torch.float8_e4m3fn).reshape(x.shape).contiguous(), scale.contiguous()


def dequantize_mxfp8(payload: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Reconstruct FP32 values from E4M3 payload and unswizzled E8M0 scales.

    Supports TOKEN_MAJOR and RANK_MAJOR shapes and noncontiguous views. Scale
    byte 0 represents 2**-127; byte 255 denotes NaN for the whole block.
    Results outside the FP32 range overflow to infinity.
    """
    _check_shape(payload, "payload")
    if payload.dtype != torch.float8_e4m3fn:
        raise TypeError("payload must have dtype float8_e4m3fn")
    if not isinstance(scales, torch.Tensor) or scales.dtype != torch.uint8:
        raise TypeError("scales must be a uint8 torch.Tensor")
    if scales.layout != torch.strided:
        raise ValueError("scales must have a strided layout")
    if scales.device != payload.device:
        raise ValueError("payload and scales must be on the same device")
    expected_shape = payload.shape[:-1] + (payload.shape[-1] // 32,)
    if scales.shape != expected_shape:
        raise ValueError(f"scales must have shape {tuple(expected_shape)}")
    blocks = payload.float().reshape(*expected_shape, 32)
    values = torch.ldexp(blocks, (scales.to(torch.int32) - 127).unsqueeze(-1))
    return values.masked_fill((scales == 255).unsqueeze(-1), float("nan")).reshape(payload.shape)
