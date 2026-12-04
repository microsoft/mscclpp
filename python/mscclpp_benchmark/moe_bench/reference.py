# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Element-wise reference checks and seeded MXFP8/MXFP4 SwiGLU reference math."""

from __future__ import annotations

import math

import numpy as np

from .config import MoEBenchConfig

CHECK_RTOL = 0.05
CHECK_ATOL = 0.01
# BF16 partial rounding slack: <= 2**-7 ULP on expert output + destination partial -> 2**-6 bound.
ROUNDING_SLACK = 2.0**-6
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _to_f32(t) -> np.ndarray:
    return t.detach().float().cpu().numpy() if hasattr(t, "detach") else np.asarray(t, dtype=np.float32)


def compare_outputs(
    actual, expected, rtol: float = CHECK_RTOL, atol: float = CHECK_ATOL, magnitude=None
) -> tuple[dict, dict | None]:
    """Element-wise comparison stats; avoids ``0 * inf -> NaN`` and stays JSON-safe."""
    act, exp = _to_f32(actual), _to_f32(expected)
    if act.shape != exp.shape:
        raise ValueError(f"Output shape mismatch: {act.shape} vs {exp.shape}")
    finite = np.isfinite(act) & np.isfinite(exp)
    allowed = np.float32(atol) + np.float32(rtol) * np.abs(exp)
    if magnitude is not None:
        allowed = allowed + np.float32(ROUNDING_SLACK) * np.abs(_to_f32(magnitude))
    diff = np.abs(act - exp)
    mismatched = (~finite) | (diff > allowed)
    fd, fa = diff[finite], allowed[finite]
    if fd.size:
        pos = fa > 0
        used = np.where(pos, fd / np.where(pos, fa, 1.0), np.where(fd > 0, np.inf, 0.0))
        max_used, max_abs, mean_abs = float(np.max(used)), float(np.max(fd)), float(np.mean(fd))
    else:
        max_used = max_abs = mean_abs = 0.0
    rel_l2 = (
        float(
            np.linalg.norm((act - exp).astype(np.float64)) / max(float(np.linalg.norm(exp.astype(np.float64))), 1e-30)
        )
        if bool(np.all(finite))
        else None
    )
    stats = {
        "max_tolerance_fraction": max_used if math.isfinite(max_used) else None,
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "mismatched_elements": int(np.sum(mismatched)),
        "non_finite_elements": int(np.sum(~np.isfinite(act))),
        "total_elements": int(act.size),
        "relative_l2": rel_l2,
    }
    first = None
    if stats["mismatched_elements"]:
        coord = tuple(int(c) for c in np.argwhere(mismatched)[0])
        a_val, e_val = float(act[coord]), float(exp[coord])
        first = {
            "index": list(coord),
            "actual": a_val if math.isfinite(a_val) else None,
            "expected": e_val if math.isfinite(e_val) else None,
        }
    return stats, first


def make_input(tokens: int, hidden: int, seed: int, rank: int, device):
    import torch

    gen = torch.Generator(device=device).manual_seed(seed + rank)
    return torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen)


def make_expert_weights(hidden: int, intermediate: int, expert_id: int, seed: int, device):
    import torch

    gen = torch.Generator(device=device).manual_seed(seed + 100_000 + expert_id)
    return tuple(
        torch.randn((r, c), dtype=torch.bfloat16, device=device, generator=gen).mul_(1.0 / math.sqrt(r))
        for r, c in ((hidden, intermediate), (hidden, intermediate), (intermediate, hidden))
    )


def pack_swiglu_fc1(gate, up):
    """Pack Torch [H, I] gate/up weights into CuTe's [2I, H] 64-row interleaved (up, gate) layout."""
    import torch

    hidden, inter = gate.shape
    return torch.stack(
        (up.T.reshape(inter // 64, 64, hidden), gate.T.reshape(inter // 64, 64, hidden)),
        dim=1,
    ).reshape(2 * inter, hidden)


def decode_mx(payload, sf, bits: int, *, swizzled: bool = False):
    import torch

    rows, cols = payload.shape
    k = cols * (2 if bits == 4 else 1)
    if swizzled:
        codes = (
            sf.reshape(-1)
            .view((rows + 127) // 128, (k // 32 + 3) // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape((rows + 127) // 128 * 128, (k // 32 + 3) // 4 * 4)[:rows, : k // 32]
        )
    else:
        codes = sf.reshape(rows, k // 32)
    scales = torch.exp2(codes.to(torch.int32).float() - 127)
    if bits == 4:
        lut = torch.tensor(E2M1_VALUES, device=payload.device, dtype=torch.float32)
        vals = lut[torch.stack((payload & 15, payload >> 4), dim=-1).reshape(rows, k).long()]
    else:
        vals = payload.float()
    return (vals.reshape(rows, k // 32, 32) * scales[:, :, None]).reshape(rows, k)


def quantize_mxfp8_ref(x):
    import torch

    blocks = x.float().reshape(x.shape[0], -1, 32)
    scale = torch.exp2(torch.ceil(torch.log2((blocks.abs().amax(-1) / 448.0).clamp_min(2.0**-126))))
    vals = (blocks / scale[:, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (vals * scale[:, :, None]).reshape_as(x)


def unfused_reference_output(config: MoEBenchConfig, x, ids, weights):
    """Independent per-rank ``(expected, magnitude)`` reference for unfused MoE layers."""
    import torch
    import torch.nn.functional as F
    from .backends.compute_flashinfer import quantize_weights

    routes = torch.zeros((x.shape[0], config.top_k, config.hidden), device=x.device, dtype=torch.bfloat16)
    if config.compute == "identity":
        for s in range(config.top_k):
            routes[:, s] = torch.where((ids[:, s] >= 0)[:, None], x, torch.zeros_like(x))
    else:
        for expert in torch.unique(ids[ids >= 0]).tolist():
            tok, slot = (ids == expert).nonzero(as_tuple=True)
            gate, up, down = make_expert_weights(config.hidden, config.intermediate, int(expert), config.seed, x.device)
            first = pack_swiglu_fc1(gate, up)
            w1, w2 = (decode_mx(*quantize_weights(w), 4, swizzled=True) for w in (first, down.T))
            proj = (quantize_mxfp8_ref(x[tok]) @ w1.T).reshape(tok.numel(), -1, 2, 64)
            up_o, gate_o = proj[:, :, 0].reshape(tok.numel(), -1), proj[:, :, 1].reshape(tok.numel(), -1)
            routes[tok, slot] = (quantize_mxfp8_ref(F.silu(gate_o) * up_o) @ w2.T).bfloat16()

    expected, magnitude = torch.zeros_like(x, dtype=torch.float32), torch.zeros_like(x, dtype=torch.float32)
    if config.comm == "mscclpp-ep" and config.combine_mode == "rank_local_reduce":
        for dst in range(config.world_size):
            part = torch.zeros_like(expected)
            for s in range(config.top_k):
                sel = (ids[:, s] >= 0) & (ids[:, s] // config.experts_per_rank == dst)
                part.addcmul_(routes[:, s].float(), weights[:, s].masked_fill(~sel, 0.0).unsqueeze(-1))
            expected.add_(part.to(torch.bfloat16).float())
    else:
        for s in range(config.top_k):
            expected.addcmul_(routes[:, s].float(), weights[:, s].masked_fill(ids[:, s] < 0, 0.0).unsqueeze(-1))
    for s in range(config.top_k):
        magnitude.addcmul_(
            routes[:, s].float().abs(), weights[:, s].masked_fill(ids[:, s] < 0, 0.0).abs().unsqueeze(-1)
        )
    return expected.to(torch.bfloat16), magnitude
