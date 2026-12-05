# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Unified MoE layer backend base class and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from ..config import MoEBenchConfig


class MoELayerBackend(ABC):
    """Unified interface for ANY MoE implementation (unfused EP+GEMM or fused single-kernel)."""

    def __init__(self, config: MoEBenchConfig, rank: int, device: Any) -> None:
        self.config, self.rank, self.device = config, rank, device

    @abstractmethod
    def setup(
        self,
        inputs: Any,
        topk_ids: Any,
        topk_weights: Any,
        *,
        active_tokens: int | None = None,
        local_counts: list[int] | None = None,
    ) -> None: ...

    @abstractmethod
    def run_layer(self, inputs: Any, topk_ids: Any, topk_weights: Any, *, events: list[Any] | None = None) -> Any: ...

    def capture_graph(self, mode: str, batch_size: int) -> bool:
        if mode == "none":
            return False
        raise NotImplementedError(f"{type(self).__name__} does not support graph mode {mode!r}")

    def replay_graph(self) -> Any:
        raise NotImplementedError(f"{type(self).__name__} has no captured layer graph")

    def refresh_input(self, inputs: Any) -> None:
        """Sync mutated inputs into backend-owned direct staging buffers (used outside timing by --check)."""

    def supports_phases(self) -> bool:
        return False

    def weight_sha256(self) -> str | None:
        """Optional SHA-256 digest of initialized local expert weights for provenance."""
        return None

    def reference_output(self, inputs: Any, topk_ids: Any, topk_weights: Any) -> tuple[Any, Any | None]:
        raise NotImplementedError(f"{type(self).__name__} does not implement a reference checker")

    @abstractmethod
    def metadata(self) -> dict[str, Any]: ...

    @abstractmethod
    def close(self) -> None: ...


_REGISTRY: dict[str, Callable[[MoEBenchConfig, int, Any], MoELayerBackend]] = {}


def register_backend(name: str, factory: Callable[[MoEBenchConfig, int, Any], MoELayerBackend]) -> None:
    if not name or not isinstance(name, str):
        raise ValueError("Backend name must be a nonempty string")
    _REGISTRY[name] = factory


def list_backends() -> list[str]:
    return sorted(_REGISTRY)


def create_layer_backend(name: str, config: MoEBenchConfig, rank: int, device: Any) -> MoELayerBackend:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown MoE backend {name!r}; registered: {list_backends()}")
    return _REGISTRY[name](config, rank, device)
