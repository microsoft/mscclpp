# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Built-in MoE layer backends and public backend registry."""

from .base import (
    CommBackend,
    ComputeBackend,
    MoELayerBackend,
    create_layer_backend,
    list_backends,
    register_backend,
)
from .megamoe import MegaMoELayer, is_megamoe_available
from .unfused import IdentityCompute, UnfusedMoELayer

register_backend("unfused", UnfusedMoELayer)
register_backend("megamoe", MegaMoELayer)

__all__ = [
    "CommBackend",
    "ComputeBackend",
    "IdentityCompute",
    "MegaMoELayer",
    "MoELayerBackend",
    "UnfusedMoELayer",
    "create_layer_backend",
    "is_megamoe_available",
    "list_backends",
    "register_backend",
]
