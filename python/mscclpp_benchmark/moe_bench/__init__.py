# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Unified MoE benchmark covering unfused EP + grouped-GEMM and fused kernels."""

from .backends import (
    CommBackend,
    ComputeBackend,
    MoELayerBackend,
    create_layer_backend,
    list_backends,
    register_backend,
)
from .config import MoEBenchConfig, build_parser, config_from_args
from .runner import run_benchmark

__all__ = [
    "CommBackend",
    "ComputeBackend",
    "MoEBenchConfig",
    "MoELayerBackend",
    "build_parser",
    "config_from_args",
    "create_layer_backend",
    "list_backends",
    "register_backend",
    "run_benchmark",
]
