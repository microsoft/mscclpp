# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""GPU-specific exact-match loading of MegaMoE W4A8 and W8A16 JIT policies."""

from copy import deepcopy
from dataclasses import asdict, fields
import json
from pathlib import Path

from .jit import W4A8KernelConfig, W8A16KernelConfig

PROFILE_VERSION = 1
PROFILE_KIND = "mscclpp-native-megamoe-kernel-profiles"
_LEGACY_W4A8_PROFILE_KIND = "mscclpp-native-megamoe-w4a8-kernel-profiles"
_SUPPORTED_PROFILE_KINDS = (PROFILE_KIND, _LEGACY_W4A8_PROFILE_KIND)
DEFAULT_PROFILE_PATH = Path(__file__).with_name("megamoe_profiles.json")

_MATCH_REQUIRED_FIELDS = (
    "world_size",
    "max_tokens",
    "hidden",
    "intermediate",
    "local_experts",
    "top_k",
    "gate_up_clamp",
)
_MATCH_ALLOWED_FIELDS = _MATCH_REQUIRED_FIELDS + ("weight_dtype",)
_W4A8_CONFIG_FIELDS = tuple(field.name for field in fields(W4A8KernelConfig))
_W8A16_CONFIG_FIELDS = tuple(field.name for field in fields(W8A16KernelConfig))
_W4A8_OPTIONAL_CONFIG = (
    "fixed_token_count",
    "expert_major_tasks",
    "cache_weights",
    "cluster_size",
    "adaptive_cache_weights",
    "balanced_token_tiles",
    "balanced_token_alignment",
    "offload_output_store",
    "spread_cluster_scheduling",
    "bulk_reduce_combine",
    "dynamic_scheduling",
    "activation_stages",
    "hybrid",
)
_W8A16_OPTIONAL_CONFIG = (
    "fixed_token_count",
    "expert_major_tasks",
    "cache_weights",
    "adaptive_cache_weights",
    "balanced_token_tiles",
    "balanced_token_alignment",
    "spread_cluster_scheduling",
    "dynamic_scheduling",
)


class MoEKernelProfileMismatchError(ValueError):
    """No MegaMoE policy exactly covers the requested GPU and workload."""


def _fields(value, allowed, required, label):
    if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
        raise ValueError(f"{label}: expected fields {sorted(required)}; allowed fields {sorted(allowed)}")


def _integer(value, name, minimum=1):
    if type(value) is not int or not minimum <= value <= 2**31 - 1:
        raise ValueError(f"{name} must be an integer in [{minimum}, 2**31-1]")
    return value


def _validate_match(value):
    _fields(value, _MATCH_ALLOWED_FIELDS, _MATCH_REQUIRED_FIELDS, "MegaMoE profile match")
    for name in ("world_size", "max_tokens", "hidden", "intermediate", "local_experts", "top_k"):
        _integer(value[name], name)
    if value["hidden"] % 128 or value["intermediate"] % 128:
        raise ValueError("MegaMoE profile hidden and intermediate must be divisible by 128")
    if value["gate_up_clamp"] != "negative":
        raise ValueError("MegaMoE profile entries currently require an unclamped activation")
    weight_dtype = value.get("weight_dtype", "mxfp4")
    if weight_dtype not in ("mxfp4", "mxfp8"):
        raise ValueError(f"MegaMoE profile weight_dtype must be 'mxfp4' or 'mxfp8'; got {weight_dtype!r}")
    normalized = dict(value)
    normalized["weight_dtype"] = weight_dtype
    return normalized


def _validate_entry_config(raw_config, weight_dtype):
    if weight_dtype == "mxfp8":
        required = tuple(name for name in _W8A16_CONFIG_FIELDS if name not in _W8A16_OPTIONAL_CONFIG)
        _fields(raw_config, _W8A16_CONFIG_FIELDS, required, "W8A16 kernel config")
        return asdict(W8A16KernelConfig(**raw_config))
    required = tuple(name for name in _W4A8_CONFIG_FIELDS if name not in _W4A8_OPTIONAL_CONFIG)
    _fields(raw_config, _W4A8_CONFIG_FIELDS, required, "W4A8 kernel config")
    return asdict(W4A8KernelConfig(**raw_config))


def _validate_gpu_profile(value):
    _fields(value, ("entries", "provenance"), ("entries", "provenance"), "MegaMoE GPU profile")
    if not isinstance(value["entries"], list) or not value["entries"]:
        raise ValueError("MegaMoE kernel profile requires entries")

    entries = []
    seen = set()
    for entry in value["entries"]:
        _fields(entry, ("match", "config"), ("match", "config"), "MegaMoE kernel profile entry")
        match = _validate_match(entry["match"])
        config = _validate_entry_config(entry["config"], match["weight_dtype"])
        key = json.dumps(match, sort_keys=True, separators=(",", ":"))
        if key in seen:
            raise ValueError("duplicate exact MegaMoE kernel profile match")
        seen.add(key)
        entries.append({"match": match, "config": config})

    provenance_fields = ("created_at", "measured_at", "hardware", "source", "scope")
    _fields(value["provenance"], provenance_fields, provenance_fields, "MegaMoE kernel profile provenance")
    if any(
        not isinstance(value["provenance"][name], str) or not value["provenance"][name] for name in provenance_fields
    ):
        raise ValueError("MegaMoE kernel profile provenance values must be nonempty strings")
    return {
        "entries": entries,
        "provenance": dict(value["provenance"]),
    }


def _gpu_key(device_name):
    if not isinstance(device_name, str) or not device_name.strip():
        raise ValueError("GPU device name must be a nonempty string")
    return device_name.strip().removeprefix("NVIDIA ")


def _current_gpu_name():
    import torch

    return torch.cuda.get_device_name()


def _validate_profile(value):
    if not isinstance(value, dict):
        raise ValueError("MegaMoE kernel profile must be an object")
    metadata = ("_license", "version", "kind")
    gpu_keys = tuple(key for key in value if key not in metadata)
    _fields(value, metadata + gpu_keys, ("version", "kind"), "MegaMoE kernel profile")
    if type(value["version"]) is not int or value["version"] != PROFILE_VERSION:
        raise ValueError("unsupported MegaMoE kernel profile version")
    if value["kind"] not in _SUPPORTED_PROFILE_KINDS:
        raise ValueError("unsupported MegaMoE kernel profile kind")
    if not gpu_keys:
        raise ValueError("MegaMoE kernel profile requires GPU sections")
    profiles = {}
    for gpu in gpu_keys:
        if gpu != _gpu_key(gpu):
            raise ValueError(f"GPU profile key must be canonical, for example 'GB300': {gpu!r}")
        profiles[gpu] = _validate_gpu_profile(value[gpu])
    return {"version": PROFILE_VERSION, "kind": value["kind"], **profiles}


def _load_profiles(profile_path=None):
    """Load and validate W4A8/W8A16 policies grouped by GPU model."""
    path = DEFAULT_PROFILE_PATH if profile_path is None else Path(profile_path)
    with path.open(encoding="utf-8") as source:
        return deepcopy(_validate_profile(json.load(source)))


def resolve_moe_kernel_config(config, *, profile_path=None, device_name=None):
    """Resolve an exact W4A8 or W8A16 policy for the current GPU, or an explicit offline device name."""
    from .api import MegaMoEConfig

    if not isinstance(config, MegaMoEConfig):
        raise TypeError("config must be a MegaMoEConfig")
    actual = {
        "world_size": config.world_size,
        "max_tokens": config.max_tokens,
        "hidden": config.hidden,
        "intermediate": config.intermediate,
        "local_experts": config.local_experts,
        "top_k": config.top_k,
        "gate_up_clamp": "negative" if config.gate_up_clamp < 0 else "nonnegative",
        "weight_dtype": config.weight_dtype,
    }
    profile = _load_profiles(profile_path)
    gpu = _gpu_key(_current_gpu_name() if device_name is None else device_name)
    if gpu not in profile or not isinstance(profile[gpu], dict):
        raise MoEKernelProfileMismatchError(f"no MegaMoE kernel profile for GPU {gpu!r}")
    matches = [entry for entry in profile[gpu]["entries"] if entry["match"] == actual]
    if len(matches) != 1:
        requested = ", ".join(f"{name}={actual[name]!r}" for name in _MATCH_ALLOWED_FIELDS)
        raise MoEKernelProfileMismatchError(f"no exact MegaMoE kernel profile entry for GPU {gpu!r}: {requested}")
    config_cls = W8A16KernelConfig if config.is_w8a16 else W4A8KernelConfig
    return config_cls(**matches[0]["config"])
