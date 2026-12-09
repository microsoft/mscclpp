# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Built-in MoE layer backends registered into the unified benchmark."""

from .base import MoELayerBackend, create_layer_backend, list_backends, register_backend
from .unfused import UnfusedMoELayer

register_backend("unfused", UnfusedMoELayer)

__all__ = [
    "MoELayerBackend",
    "UnfusedMoELayer",
    "create_layer_backend",
    "list_backends",
    "register_backend",
]
