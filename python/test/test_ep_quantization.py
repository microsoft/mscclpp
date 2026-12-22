# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Reference tests runnable without MPI, a driver, or compiled MSCCL++."""

import math

import pytest

torch = pytest.importorskip("torch")

from mscclpp_benchmark.moe_bench.quantization import dequantize_mxfp8, quantize_mxfp8


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_mxfp8_round_trip_strided_rank_major(device, dtype):
    maxima = torch.tensor([0.0, 448.0, 452.0, 896.0, 1.0, 2.0**-120], dtype=dtype, device=device)
    x = maxima.reshape(2, 3, 1).expand(-1, -1, 96).transpose(0, 1)

    payload, scales = quantize_mxfp8(x)

    assert payload.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.uint8
    assert payload.shape == x.shape
    assert scales.shape == (3, 2, 3)
    assert payload.device == scales.device == x.device
    assert payload.is_contiguous() and scales.is_contiguous()
    expected = torch.tensor([127, 127, 128, 128, 119, 1], dtype=torch.uint8, device=device)
    if dtype == torch.float16:
        expected[-1] = 127  # This input underflows to zero before quantization.
    expected = expected.reshape(2, 3, 1).expand(-1, -1, 3).transpose(0, 1)
    torch.testing.assert_close(scales, expected, rtol=0, atol=0)
    decoded = dequantize_mxfp8(payload.transpose(0, 1), scales.transpose(0, 1)).transpose(0, 1)
    assert decoded.dtype == torch.float32
    torch.testing.assert_close(decoded, x.float(), rtol=0.01, atol=0)


def test_mxfp8_all_finite_bfloat16_scales():
    magnitudes = torch.arange(0x7F80, dtype=torch.int16).view(torch.bfloat16).float()
    values = torch.cat((magnitudes, -magnitudes))
    x = values[:, None].expand(-1, 32)

    payload, scales = quantize_mxfp8(x)

    def oracle(value):
        if value == 0:
            return 127
        mantissa, exponent = math.frexp(abs(value))
        return min(254, max(1, exponent - 9 + (mantissa > 0.875) + 127))

    expected = torch.tensor([oracle(value) for value in values.tolist()], dtype=torch.uint8)
    torch.testing.assert_close(scales[:, 0], expected, rtol=0, atol=0)
    assert payload.float().isfinite().all()
    torch.testing.assert_close(payload.float().signbit()[:, 0], values.signbit(), rtol=0, atol=0)


def test_mxfp8_independent_scales_per_block():
    values = torch.arange(-16, 16, dtype=torch.float32) / 2
    x = (values[None, :] * torch.tensor([2.0**-10, 1.0, 2.0**20])[:, None]).reshape(1, 96)

    payload, scales = quantize_mxfp8(x)

    torch.testing.assert_close(scales, torch.tensor([[112, 122, 142]], dtype=torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(dequantize_mxfp8(payload, scales), x, rtol=0, atol=0)


def test_mxfp8_scale_boundaries_and_nan():
    scales = torch.arange(256, dtype=torch.uint8).reshape(256, 1)
    payload = torch.ones((256, 32)).to(torch.float8_e4m3fn)
    decoded = dequantize_mxfp8(payload, scales)

    expected = torch.tensor([math.ldexp(1.0, code - 127) for code in range(255)], dtype=torch.float32)
    torch.testing.assert_close(decoded[:255], expected[:, None].expand(-1, 32), rtol=0, atol=0)
    assert decoded[255].isnan().all()


def test_mxfp8_empty_tokens():
    payload, scales = quantize_mxfp8(torch.empty((0, 96), dtype=torch.bfloat16))
    assert payload.shape == (0, 96)
    assert scales.shape == (0, 3)
    assert dequantize_mxfp8(payload, scales).shape == (0, 96)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_mxfp8_rejects_nonfinite_input(value):
    x = torch.zeros((1, 32))
    x[0, 0] = value
    with pytest.raises(ValueError, match="finite"):
        quantize_mxfp8(x)


@pytest.mark.parametrize("shape", [(32,), (1, 0), (1, 33)])
def test_mxfp8_rejects_invalid_shape(shape):
    with pytest.raises(ValueError, match="divisible by 32"):
        quantize_mxfp8(torch.empty(shape))


def test_mxfp8_rejects_invalid_types_and_scales():
    with pytest.raises(TypeError, match="torch.Tensor"):
        quantize_mxfp8([[1.0] * 32])
    with pytest.raises(TypeError, match="dtype"):
        quantize_mxfp8(torch.ones((1, 32), dtype=torch.int32))
    with pytest.raises(TypeError, match="float8_e4m3fn"):
        dequantize_mxfp8(torch.ones((1, 32)), torch.ones((1, 1), dtype=torch.uint8))
    payload, scales = quantize_mxfp8(torch.ones((1, 32)))
    with pytest.raises(TypeError, match="uint8"):
        dequantize_mxfp8(payload, scales.float())
    with pytest.raises(ValueError, match="shape"):
        dequantize_mxfp8(payload, scales.expand(2, 1))
    with pytest.raises(ValueError, match="same device"):
        dequantize_mxfp8(payload, torch.empty((1, 1), dtype=torch.uint8, device="meta"))
