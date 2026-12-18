# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Rank-local storage for packed MegaMoE replicas selected by EPLB."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .api import MegaMoEConfig


class ExpertSlot:
    """One rank-local HBM buffer shared by registered replicas.

    Share the slot between contexts with the same packed weight layout.
    The forward launches the transfer. Order all calls and
    graph replays on one stream. Rebalance between batches, outside capture.
    """

    def __init__(self, config: MegaMoEConfig):
        from .api import MegaMoEConfig, is_available

        if not isinstance(config, MegaMoEConfig):
            raise TypeError("config must be a MegaMoEConfig")
        if config.compute_only or (config.num_experts == 1 and not config.combine_route_weights):
            raise ValueError("ExpertSlot requires routed MegaMoE")
        if not is_available():
            raise RuntimeError("ExpertSlot requires a build with native MegaMoE")
        import torch
        from mscclpp import _mscclpp

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Construct ExpertSlot outside CUDA Graph capture")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.config = config
        self._native = _mscclpp.CppExpertSlot(config._to_native())

    def register(self) -> Replica:
        """Reserve a stable source ID without allocating a snapshot or another HBM slot."""
        return Replica(self)

    @property
    def weight_bytes(self) -> tuple[int, ...]:
        """Bytes per expert slice in ``MegaMoE.weight_views()`` order, for EPLB receives."""
        return tuple(self._native.weight_bytes)

    @property
    def submitted(self) -> int:
        """Number of H2D requests submitted for this slot, not a completion fence."""
        return self._native.submitted


class Replica:
    """A source registered with an ExpertSlot. EPLB owns the mapping to model layers."""

    def __init__(self, slot: ExpertSlot):
        if not isinstance(slot, ExpertSlot):
            raise TypeError("slot must be an ExpertSlot")
        import torch
        from mscclpp import _mscclpp

        with torch.cuda.device(slot.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Register replicas outside CUDA Graph capture")
            self._slot = slot
            self._native = _mscclpp.CppReplica(slot._native)

    def set_weights(self, packed) -> None:
        """Snapshot four packed expert slices from ``weight_views()``, or pass None to remove.

        Accepts contiguous uint8 vectors on CPU or this GPU, in FC1, FC1 scale,
        FC2, FC2 scale order. Replacing or clearing the snapshot preserves captured graphs.
        """
        import torch

        device = self._slot.device
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Update C2C assignments outside CUDA Graph capture")
            if packed is None:
                self._native.clear_weights()
                return
            sizes = self._slot.weight_bytes
            if not isinstance(packed, (tuple, list)) or len(packed) != len(sizes):
                raise ValueError("packed must contain four expert slices")
            for part, size in zip(packed, sizes):
                if not isinstance(part, torch.Tensor) or part.dtype != torch.uint8:
                    raise TypeError("packed expert slices must be uint8 tensors")
                if part.shape != (size,) or not part.is_contiguous():
                    raise ValueError(f"expected a contiguous packed expert slice of {size} bytes")
                if part.device.type != "cpu" and part.device != device:
                    raise ValueError(f"packed expert slices must be on CPU or {device}")
            self._native.set_weights(*(part.data_ptr() for part in packed))
