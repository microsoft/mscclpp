# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Native CUDA MegaMoE on an MSCCL++-registered NVLink workspace."""

from .api import MegaMoE, MegaMoEConfig, is_available
from .expert_slot import ExpertSlot, Replica
from .profiles import MoEKernelProfileMismatchError, resolve_moe_kernel_config

__all__ = [
    "ExpertSlot",
    "MegaMoE",
    "MegaMoEConfig",
    "Replica",
    "MoEKernelProfileMismatchError",
    "is_available",
    "resolve_moe_kernel_config",
]
