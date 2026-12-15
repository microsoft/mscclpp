# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Offline compilation and content-addressed caching of native MegaMoE variants."""

from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time

_ARCHITECTURES = {(10, 0): "sm_100f", (10, 3): "sm_100f", (10, 7): "sm_100f"}
_CACHE_FORMAT_VERSION = 3
_BUILD_FORMAT_VERSION = 4


@dataclass(frozen=True)
class W4A8KernelConfig:
    """Compile-time W4A8 policy for one external native JIT module.

    ``tile_n`` selects the N128 (default), N192, or N256 upper bound. Activation
    loads and MMA rows shrink at runtime for partial tiles; N32/N64 are not
    separate selectable JIT policies.
    ``fixed_token_count=True`` opts captured decode into equal input row counts
    on all ranks. Masked routes may still differ. False supports ragged prefill.
    ``expert_major_tasks`` orders output tiles across each expert's token blocks.
    ``cache_weights`` gives all weights and their scales normal rather than evict-first
    L2 priority. Alternatively, ``adaptive_cache_weights`` selects normal priority only
    when an expert's total routed rows exceed ``tile_n``. The two cache policies are
    mutually exclusive and independent of ``expert_major_tasks``; all default to false.
    ``balanced_token_tiles`` partitions multi-tile experts with ``balanced_token_alignment``
    rows (16 or 32, default 32). N256 has a 240-row cap and only supports 16.
    ``offload_output_store`` offloads FC2 remote bulk stores onto four spare warps
    (requires ``epilogue_warps=4``, ``epilogue_tokens=32``, ``dispatch_warps>=4``,
    and at least four spare warps).
    ``spread_cluster_scheduling`` requests ``cudaClusterSchedulingPolicySpread``
    across GPCs at launch.
    ``dynamic_scheduling`` lets each cluster claim routed GEMM tasks from a device-local counter.
    ``bulk_reduce_combine`` combines FC2 outputs in-place via BF16 TMA bulk-reduce
    stores using a 2-slot ring buffer instead of a separate FP32 combine pass
    (applies to W4A8 MXFP8 when ``not compute_only``, ``not combine_route_weights``,
    and ``top_k >= 2``).
    ``cluster_size`` selects one or two cooperating CTAs. The output-feature
    tile is 128 elements per CTA (128 or 256 per cluster); ``tile_n`` is unchanged.
    """

    tile_n: int = 128
    tile_k: int = 128
    load_stages: int = 8
    num_warps: int = 16
    transfer_registers: int = 128
    load_warps: int = 2
    epilogue_tokens: int = 32
    epilogue_warps: int = 4
    epilogue_registers: int = 224
    dispatch_chunk: int = 4096
    dispatch_warps: int = 4
    dispatch_stages: int = 1
    fixed_token_count: bool = False
    expert_major_tasks: bool = False
    cache_weights: bool = False
    cluster_size: int = 2
    adaptive_cache_weights: bool = False
    balanced_token_tiles: bool = False
    offload_output_store: bool = False
    spread_cluster_scheduling: bool = False
    bulk_reduce_combine: bool = False
    balanced_token_alignment: int | None = None
    dynamic_scheduling: bool = False

    def __post_init__(self):
        if self.balanced_token_alignment is None:
            object.__setattr__(self, "balanced_token_alignment", 16 if self.tile_n == 256 else 32)
        allowed = (
            ("cluster_size", (1, 2)),
            ("tile_n", (128, 192, 256)),
            ("tile_k", (128, 256, 512)),
            ("num_warps", (12, 16)),
            ("transfer_registers", (32, 64, 96, 128)),
            ("load_warps", (1, 2)),
            ("epilogue_tokens", (16, 32)),
            ("epilogue_warps", (4, 8)),
            ("dispatch_chunk", (512, 1024, 2048, 2560, 3072, 4096)),
            ("dispatch_warps", (2, 4, 8)),
            ("dispatch_stages", (1, 2)),
            ("balanced_token_alignment", (16,) if self.tile_n == 256 else (16, 32)),
        )
        for name, values in allowed:
            value = getattr(self, name)
            if type(value) is not int or value not in values:
                raise ValueError(f"{name} must be one of {values}")
        if type(self.load_stages) is not int or not 2 <= self.load_stages <= 10:
            raise ValueError("load_stages must be an integer in [2, 10]")
        if type(self.epilogue_registers) is not int or not 128 <= self.epilogue_registers <= 224:
            raise ValueError("epilogue_registers must be an integer in [128, 224]")
        if self.epilogue_registers % 8:
            raise ValueError("epilogue_registers must be divisible by 8")
        if type(self.fixed_token_count) is not bool:
            raise ValueError("fixed_token_count must be bool")
        for name in (
            "expert_major_tasks",
            "cache_weights",
            "adaptive_cache_weights",
            "balanced_token_tiles",
            "offload_output_store",
            "spread_cluster_scheduling",
            "bulk_reduce_combine",
            "dynamic_scheduling",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be bool")
        if self.cache_weights and self.adaptive_cache_weights:
            raise ValueError("cache_weights and adaptive_cache_weights are mutually exclusive")
        if self.tile_n % self.epilogue_tokens:
            raise ValueError("epilogue_tokens must divide tile_n")
        if self.dispatch_chunk % self.tile_k:
            raise ValueError("dispatch_chunk must be divisible by tile_k")
        if self.epilogue_warps + 4 + self.dispatch_warps > self.num_warps:
            raise ValueError("warp roles exceed num_warps")
        if self.offload_output_store and not (
            self.dispatch_warps >= 4
            and self.epilogue_tokens == 32
            and self.epilogue_warps == 4
            and self.num_warps - (self.epilogue_warps + 4 + self.dispatch_warps) >= 4
        ):
            raise ValueError(
                "offload_output_store requires epilogue_warps=4, epilogue_tokens=32, "
                "dispatch_warps>=4, and at least 4 spare warps"
            )
        threads = self.num_warps * 32
        epilogue_threads = self.epilogue_warps * 32
        low_register_threads = threads - epilogue_threads - 128
        registers = (
            epilogue_threads * self.epilogue_registers + 128 * self.transfer_registers + low_register_threads * 32
        )
        if low_register_threads < 0 or registers > threads * 128:
            raise ValueError("kernel configuration exceeds the CTA register budget")


@dataclass(frozen=True)
class W8A16KernelConfig:
    """Compile-time W8A16 policy for one external native JIT module.

    ``tile_n`` selects the N128 (default), N160, or N192 upper bound with runtime
    sub-tile row sizing. TMEM must satisfy ``accum_stages * tile_n + transform_stages * 64 <= 512``.
    ``balanced_token_alignment`` selects 16 or 32 rows (default 32) when ``balanced_token_tiles`` is enabled.
    ``dynamic_scheduling`` lets each routed CTA pair claim work from a device-local counter.
    """

    tile_n: int = 128
    load_stages: int = 5
    transform_stages: int = 4
    accum_stages: int = 2
    dispatch_chunk: int = 4096
    dispatch_stages: int = 2
    fixed_token_count: bool = False
    expert_major_tasks: bool = False
    cache_weights: bool = False
    adaptive_cache_weights: bool = False
    balanced_token_tiles: bool = False
    spread_cluster_scheduling: bool = False
    balanced_token_alignment: int = 32
    dynamic_scheduling: bool = False

    def __post_init__(self):
        allowed = (
            ("tile_n", (128, 160, 192)),
            ("dispatch_chunk", (512, 1024, 2048, 2560, 3072, 4096)),
            ("dispatch_stages", (1, 2)),
            ("balanced_token_alignment", (16, 32)),
        )
        for name, values in allowed:
            value = getattr(self, name)
            if type(value) is not int or value not in values:
                raise ValueError(f"{name} must be one of {values}")
        if type(self.load_stages) is not int or not 2 <= self.load_stages <= 6:
            raise ValueError("load_stages must be an integer in [2, 6]")
        if type(self.transform_stages) is not int or not 2 <= self.transform_stages <= 4:
            raise ValueError("transform_stages must be an integer in [2, 4]")
        if type(self.accum_stages) is not int or not 2 <= self.accum_stages <= 3:
            raise ValueError("accum_stages must be an integer in [2, 3]")
        if self.accum_stages * self.tile_n + self.transform_stages * 64 > 512:
            raise ValueError("W8A16 configuration exceeds the 512-column TMEM budget")
        for name in (
            "fixed_token_count",
            "expert_major_tasks",
            "cache_weights",
            "adaptive_cache_weights",
            "balanced_token_tiles",
            "spread_cluster_scheduling",
            "dynamic_scheduling",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be bool")
        if self.cache_weights and self.adaptive_cache_weights:
            raise ValueError("cache_weights and adaptive_cache_weights are mutually exclusive")


@dataclass(frozen=True)
class CompiledKernel:
    """Prepared native module; retained by a context, never rebuilt by forward."""

    config: W4A8KernelConfig | W8A16KernelConfig
    path: str
    key: str
    cache_hit: bool

    def __post_init__(self):
        if not isinstance(self.config, (W4A8KernelConfig, W8A16KernelConfig)):
            raise TypeError("config must be W4A8KernelConfig or W8A16KernelConfig")
        if not isinstance(self.path, str) or type(self.cache_hit) is not bool:
            raise TypeError("path must be a string and cache_hit must be bool")
        if self.key == "builtin":
            default = W8A16KernelConfig() if isinstance(self.config, W8A16KernelConfig) else W4A8KernelConfig()
            if self.path or self.config != default:
                raise ValueError("builtin kernel must use the default configuration and an empty path")
        elif not isinstance(self.key, str) or not re.fullmatch(r"[0-9a-f]{64}", self.key):
            raise ValueError("kernel key must be 'builtin' or a SHA256 hexadecimal digest")
        elif not isinstance(self.path, str) or not Path(self.path).is_absolute():
            raise ValueError("compiled kernel path must be absolute")


def _config_kind(config):
    if isinstance(config, W4A8KernelConfig):
        return "w4a8"
    if isinstance(config, W8A16KernelConfig):
        return "w8a16"
    raise TypeError("config must be W4A8KernelConfig or W8A16KernelConfig")


def _config_from_build(build):
    kind = build.get("kernel_kind")
    values = build.get("config")
    if not isinstance(values, dict):
        raise ValueError("MegaMoE JIT manifest has an invalid configuration")
    if kind == "w4a8":
        return W4A8KernelConfig(**values)
    if kind == "w8a16":
        return W8A16KernelConfig(**values)
    raise ValueError("MegaMoE JIT manifest has an unsupported kernel kind")


def _compile_definitions(config):
    if isinstance(config, W4A8KernelConfig):
        values = asdict(config)
        names = {
            "tile_n": "TILE_N",
            "tile_k": "TILE_K",
            "load_stages": "LOAD_STAGES",
            "num_warps": "NUM_WARPS",
            "transfer_registers": "TRANSFER_REGISTERS",
            "load_warps": "LOAD_WARPS",
            "epilogue_tokens": "EPILOGUE_TOKENS",
            "epilogue_warps": "EPILOGUE_WARPS",
            "epilogue_registers": "EPILOGUE_REGISTERS",
            "dispatch_chunk": "DISPATCH_CHUNK",
            "dispatch_warps": "DISPATCH_WARPS",
            "dispatch_stages": "DISPATCH_STAGES",
            "fixed_token_count": "FIXED_TOKEN_COUNT",
            "expert_major_tasks": "EXPERT_MAJOR_TASKS",
            "cache_weights": "CACHE_WEIGHTS",
            "adaptive_cache_weights": "ADAPTIVE_CACHE_WEIGHTS",
            "balanced_token_tiles": "BALANCED_TOKEN_TILES",
            "balanced_token_alignment": "BALANCED_TOKEN_ALIGNMENT",
            "offload_output_store": "OFFLOAD_OUTPUT_STORE",
            "spread_cluster_scheduling": "SPREAD_CLUSTER_SCHEDULING",
            "bulk_reduce_combine": "BULK_REDUCE_COMBINE",
            "dynamic_scheduling": "DYNAMIC_SCHEDULING",
            "cluster_size": "CLUSTER_SIZE",
        }
        return [
            *[
                f"-DMSCCLPP_MEGAMOE_W4_{names[name]}={int(value) if isinstance(value, bool) else value}"
                for name, value in values.items()
            ],
        ]
    if isinstance(config, W8A16KernelConfig):
        values = asdict(config)
        names = {
            "tile_n": "TILE_N",
            "load_stages": "LOAD_STAGES",
            "transform_stages": "TRANSFORM_STAGES",
            "accum_stages": "ACCUM_STAGES",
            "dispatch_chunk": "DISPATCH_CHUNK",
            "dispatch_stages": "DISPATCH_STAGES",
            "fixed_token_count": "FIXED_TOKEN_COUNT",
            "expert_major_tasks": "EXPERT_MAJOR_TASKS",
            "cache_weights": "CACHE_WEIGHTS",
            "adaptive_cache_weights": "ADAPTIVE_CACHE_WEIGHTS",
            "balanced_token_tiles": "BALANCED_TOKEN_TILES",
            "balanced_token_alignment": "BALANCED_TOKEN_ALIGNMENT",
            "spread_cluster_scheduling": "SPREAD_CLUSTER_SCHEDULING",
            "dynamic_scheduling": "DYNAMIC_SCHEDULING",
        }
        return [
            "-DMSCCLPP_MEGAMOE_JIT_W8=1",
            *[
                f"-DMSCCLPP_MEGAMOE_W8_{names[name]}={int(value) if isinstance(value, bool) else value}"
                for name, value in values.items()
            ],
        ]
    raise TypeError("config must be W4A8KernelConfig or W8A16KernelConfig")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_hash(root, suffixes):
    root = Path(root)
    files = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix in suffixes)
    if not files:
        raise FileNotFoundError(f"No required source/header files found under {root}")
    return _digest({str(path.relative_to(root)): _file_hash(path) for path in files})


def _package_root():
    return Path(__file__).resolve().parents[1]


def _source_root():
    installed = _package_root() / "share/mscclpp/megamoe"
    checkout = Path(__file__).resolve().parents[3] / "src/ext/megamoe"
    for root in (installed, checkout):
        if (root / "kernels/sm100/megamoe_w4a8.cu").is_file():
            return root
    raise FileNotFoundError("MegaMoE JIT sources are missing; reinstall a build with MSCCLPP_BUILD_EXT_MEGAMOE=ON")


def _library(name):
    installed = _package_root() / "lib" / f"lib{name}.so.0"
    if installed.is_file():
        return installed.resolve()
    prefix = f"lib{name}.so"
    loaded = sorted(
        {
            Path(line.split()[-1]).resolve()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "/" in line and Path(line.split()[-1]).name.startswith(prefix)
        }
    )
    if len(loaded) == 1:
        return loaded[0]
    raise FileNotFoundError(f"Required native library not found: {installed}")


def _check_device(device=None):
    import torch

    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("MegaMoE JIT requires NVIDIA CUDA")
    device = torch.cuda.current_device() if device is None else device
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare MegaMoE kernels outside CUDA Graph capture")
        capability = torch.cuda.get_device_capability(device)
        if capability not in _ARCHITECTURES:
            raise RuntimeError("MegaMoE JIT requires an SM100-family GPU")
    return torch.cuda.get_device_properties(device), _ARCHITECTURES[capability]


def runtime_fingerprint(device=None):
    """Return an exact cache/profile environment key without invoking a compiler."""
    import torch

    properties, architecture = _check_device(device)
    driver = ctypes.CDLL("libcuda.so.1")
    version = ctypes.c_int()
    driver.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    driver.cuDriverGetVersion.restype = ctypes.c_int
    status = driver.cuDriverGetVersion(ctypes.byref(version))
    if status:
        raise RuntimeError(f"cuDriverGetVersion failed with CUDA driver status {status}")
    return {
        "gpu_name": properties.name,
        "sm_count": properties.multi_processor_count,
        "arch": architecture,
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cuda_driver_version": version.value,
        "native_library_sha256": _file_hash(_library("mscclpp_megamoe")),
        "core_library_sha256": _file_hash(_library("mscclpp")),
        "jit_source_sha256": _tree_hash(_source_root(), {".cu", ".cuh", ".hpp"}),
        "jit_builder_sha256": _file_hash(Path(__file__)),
        "cache_tag": os.environ.get("MSCCLPP_MEGAMOE_CACHE_TAG", ""),
        "tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
    }


def _cache_root(cache_dir=None):
    value = cache_dir or os.environ.get("MSCCLPP_MEGAMOE_CACHE_DIR")
    if value is None:
        value = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mscclpp/megamoe"
    return Path(value).expanduser().resolve()


@contextmanager
def _cache_lock(path, timeout):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for JIT cache lock: {path}") from None
                time.sleep(0.1)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _load_cached(key, cache_dir, environment):
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("invalid MegaMoE JIT cache key")
    folder = _cache_root(cache_dir) / key
    with (folder / "manifest.json").open() as source:
        manifest = json.load(source)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("build"), dict):
        raise ValueError(f"Invalid MegaMoE JIT manifest: {folder}")
    build = manifest["build"]
    if (
        manifest.get("version") != _CACHE_FORMAT_VERSION
        or manifest.get("key") != key
        or _digest(build) != key
        or build.get("environment") != environment
        or build.get("version") != _BUILD_FORMAT_VERSION
        or build.get("kernel_kind") not in ("w4a8", "w8a16")
        or not isinstance(build.get("config"), dict)
        or not isinstance(build.get("definitions"), list)
        or not isinstance(manifest.get("module_sha256"), str)
    ):
        raise ValueError(f"Stale or incompatible MegaMoE JIT manifest: {folder}")
    config = _config_from_build(build)
    if build["definitions"] != _compile_definitions(config):
        raise ValueError(f"Stale or incompatible MegaMoE JIT manifest: {folder}")
    module = folder / "kernel.so"
    if _file_hash(module) != manifest["module_sha256"]:
        raise ValueError(f"MegaMoE JIT module checksum mismatch: {module}")
    return CompiledKernel(config, str(module), key, True)


def load_cached_kernel(key, *, cache_dir=None, weight_dtype="mxfp4"):
    """Load a prepared module without nvcc; reject stale/corrupt entries."""
    if key == "builtin":
        default = W8A16KernelConfig() if weight_dtype == "mxfp8" else W4A8KernelConfig()
        return CompiledKernel(default, "", "builtin", True)
    return _load_cached(key, cache_dir, runtime_fingerprint())


def _tool(value, name):
    found = shutil.which(str(value))
    if found is None:
        raise FileNotFoundError(f"{name} not found: {value}")
    return str(Path(found).resolve())


def _version(tool):
    return subprocess.run(
        [tool, "--version"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()


def _run(command, log, timeout):
    # The compiler launches ptxas/linker children; a timeout must stop the group.
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            output, _ = process.communicate()
            log.write(output)
            log.flush()
            raise RuntimeError(f"MegaMoE JIT command timed out after {timeout}s; see {log.name}") from error
        log.write(output)
        log.flush()
        if process.returncode:
            raise RuntimeError(f"MegaMoE JIT command failed ({process.returncode}); see {log.name}\n{output[-4000:]}")


def compile_kernel(config, *, cache_dir=None, nvcc=None, timeout=600):
    """Compile one specialization once per host/cache, outside collective construction.

    Set ``MSCCLPP_MEGAMOE_NVCC`` (nvcc >=13.0) or ``CUDA_HOME`` if needed.
    ``MSCCLPP_MEGAMOE_CUDA_INCLUDE_DIRS`` supplies path-separated matching runtime
    include directories when compiler and runtime packages are installed separately.
    """
    if not isinstance(config, (W4A8KernelConfig, W8A16KernelConfig)):
        raise TypeError("config must be W4A8KernelConfig or W8A16KernelConfig")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < float("inf"):
        raise ValueError("timeout must be finite and positive")
    default = W8A16KernelConfig() if isinstance(config, W8A16KernelConfig) else W4A8KernelConfig()
    if config == default:
        return CompiledKernel(config, "", "builtin", True)
    environment = runtime_fingerprint()
    source_root = _source_root()
    kernel_cu = (
        "kernels/sm100/megamoe_w8a16.cu" if isinstance(config, W8A16KernelConfig) else "kernels/sm100/megamoe_w4a8.cu"
    )
    sources = [source_root / name for name in (kernel_cu, "megamoe_launch.cu", "megamoe_jit.cu")]
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(f"Required MegaMoE JIT source not found: {source}")
    installed_include = _package_root() / "include"
    checkout_include = source_root.parents[2] / "include"
    checkout_scal_include = source_root.parents[2] / "third_party/scal/include"
    scal_include = (
        checkout_scal_include
        if not (source_root / "include/scal").is_dir() and (checkout_scal_include / "scal").is_dir()
        else None
    )
    build_include = _library("mscclpp").parent.parent / "include"
    include_root = next(
        (path for path in (installed_include, build_include) if (path / "mscclpp/version.hpp").is_file()),
        installed_include,
    )
    if not (include_root / "mscclpp/version.hpp").is_file():
        raise FileNotFoundError(f"MSCCL++ development headers are required: {include_root}")
    cuda_root = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")).expanduser().resolve()
    compiler = _tool(nvcc or os.environ.get("MSCCLPP_MEGAMOE_NVCC", str(cuda_root / "bin/nvcc")), "nvcc")
    cxx = _tool(os.environ.get("CXX", "c++"), "C++ compiler")
    compiler_version = _version(compiler)
    match = re.search(r"release (\d+)\.(\d+)", compiler_version)
    if match is None or tuple(map(int, match.groups())) < (13, 0):
        raise RuntimeError("MegaMoE JIT requires CUDA nvcc/ptxas >=13.0")
    cuda_lib = cuda_root / "lib64"
    if not (cuda_lib / "libcudart.so").is_file():
        raise FileNotFoundError(f"CUDA runtime development library not found: {cuda_lib / 'libcudart.so'}")
    extra_includes = [
        Path(value).expanduser().resolve()
        for value in os.environ.get("MSCCLPP_MEGAMOE_CUDA_INCLUDE_DIRS", "").split(os.pathsep)
        if value
    ]
    ambient_includes = [
        Path(value).expanduser().resolve()
        for name in ("CPATH", "CPLUS_INCLUDE_PATH")
        for value in os.environ.get(name, "").split(os.pathsep)
        if value
    ]
    definitions = _compile_definitions(config)
    build = {
        "version": _BUILD_FORMAT_VERSION,
        "kernel_kind": _config_kind(config),
        "config": asdict(config),
        "definitions": definitions,
        "environment": environment,
        "compiler": compiler_version,
        "cxx": _version(cxx),
        "megamoe_sources_sha256": _tree_hash(source_root, {".h", ".hpp", ".cuh", ".inl", ".cu"}),
        "scal_headers_sha256": (
            _tree_hash(scal_include, {".h", ".hpp", ".cuh", ".inl"}) if scal_include is not None else ""
        ),
        "mscclpp_headers_sha256": _tree_hash(include_root, {".h", ".hpp", ".cuh", ".inl"}),
        "extra_cuda_headers_sha256": [_tree_hash(path, {".h", ".hpp", ".cuh", ".inl"}) for path in extra_includes],
        "ambient_headers_sha256": [_tree_hash(path, {".h", ".hpp", ".cuh", ".inl"}) for path in ambient_includes],
        "cuda_runtime_sha256": _file_hash(cuda_lib / "libcudart.so"),
        "compiler_environment": {
            name: os.environ.get(name, "")
            for name in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CPATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH")
        },
    }
    key = _digest(build)
    root = _cache_root(cache_dir)
    destination = root / key
    with _cache_lock(root / f"{key}.lock", timeout):
        if destination.exists():
            return _load_cached(key, root, environment)
        with tempfile.TemporaryDirectory(prefix=f".{key}.", dir=root) as temporary:
            stage = Path(temporary)
            objects = [stage / f"{source.stem}.o" for source in sources]
            module = stage / "kernel.so"
            architecture = environment["arch"]
            compute_architecture = architecture.replace("sm_", "compute_", 1)
            command = [
                compiler,
                "-ccbin",
                cxx,
                "-O3",
                "-DNDEBUG",
                "-std=c++20",
                f"--generate-code=arch={compute_architecture},code={architecture}",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-Xcompiler=-fPIC,-fvisibility=hidden",
                "-Xptxas=-v",
                "-DMSCCLPP_USE_CUDA",
                "-DMSCCLPP_MEGAMOE_JIT_MODULE=1",
                f'-DMSCCLPP_MEGAMOE_JIT_ID="{key}"',
                *definitions,
            ]
            for include in (
                *extra_includes,
                checkout_include,
                include_root,
                source_root,
                source_root / "include",
                *((scal_include,) if scal_include is not None else ()),
            ):
                command.extend(["-I", str(include)])
            commands = [
                [*command, "-c", str(source), "-o", str(obj)] for source, obj in zip(sources, objects, strict=True)
            ]
            library_root = _library("mscclpp").parent
            link = [
                cxx,
                "-shared",
                *(str(obj) for obj in objects),
                "-o",
                str(module),
                f"-L{library_root}",
                "-lmscclpp",
                f"-L{cuda_lib}",
                "-lcudart",
                "-l:libcuda.so.1",
                f"-Wl,-rpath,{library_root}:{cuda_lib}",
            ]
            with (root / f"{key}.build.log").open("w") as log:
                log.write(json.dumps({"compile": commands, "link": link}) + "\n")
                for command in commands:
                    _run(command, log, timeout)
                _run(link, log, timeout)
            for obj in objects:
                obj.unlink()
            manifest = {
                "version": _CACHE_FORMAT_VERSION,
                "key": key,
                "build": build,
                "module_sha256": _file_hash(module),
            }
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            os.replace(stage, destination)
    return CompiledKernel(config, str(destination / "kernel.so"), key, False)
