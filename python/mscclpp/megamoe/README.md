<!-- Copyright (c) Microsoft Corporation. -->
<!-- Licensed under the MIT License. -->

# MegaMoE

MegaMoE is an SM100-family routed SwiGLU expert implementation with BF16
inputs/outputs and CUDA IPC communication. It supports two weight/activation
precision modes:

- **W4A8** (`weight_dtype="mxfp4"`, default): packed MXFP4 weights with
  dynamically quantized MXFP8 (`activation_dtype="mxfp8"`) or static-scaled FP8
  (`activation_dtype="fp8_static"`) activations.
- **W8A16** (`weight_dtype="mxfp8"`, `activation_dtype="bf16"`): FP8 E4M3
  weights with E8M0 K32 block scales and BF16 activations.

## Requirements

- NVIDIA SM100-family GPU
- CUDA toolkit and `nvcc` 13.0 or newer
- One rank per GPU in the same active NVLink fabric

Build with `-DMSCCLPP_BUILD_EXT_MEGAMOE=ON`. Builds and runtime JIT compilation
require only CUDA 13.0+.

## Weights and configuration

`MegaMoEConfig` describes a routed MegaMoE context. `hidden` must be at least
4096; `hidden` and `intermediate` must be divisible by 128. Experts are
partitioned contiguously across ranks.

For W4A8, FC1 and FC2 values are packed `uint8` MXFP4 tensors:

- FC1: `[local_experts, 2 * intermediate, hidden // 2]`
- FC2: `[local_experts, hidden, intermediate // 2]`

The low nibble stores the even K element. For W8A16, FC1 and FC2 values are
`float8_e4m3fn` tensors with shapes `[local_experts, 2 * intermediate, hidden]`
and `[local_experts, hidden, intermediate]`. E8M0 scales for both modes are
canonical row-major `uint8` tensors with shape `[local_experts, M, K // 32]`.

```python
from mscclpp.megamoe import MegaMoEConfig
from mscclpp.megamoe._quantization import quantize_mxfp4

config = MegaMoEConfig(
    rank=rank,
    world_size=world_size,
    max_tokens=128,
    hidden=4096,
    intermediate=6656,
    num_experts=128,
    top_k=8,
)

fc1, fc1_scale = quantize_mxfp4(fc1_fp32)
fc2, fc2_scale = quantize_mxfp4(fc2_fp32)
```

Construction is collective and must happen outside CUDA Graph capture:

```python
from mscclpp.megamoe import MegaMoE

moe = MegaMoE(config, communicator, fc1, fc1_scale, fc2, fc2_scale)
output = moe(inputs, topk_ids, topk_weights)
```

`inputs` and outputs are BF16. Routing IDs are int32; `-1` masks an unused slot.
Routing weights are float32.

## Kernel policy and JIT

The default `W4A8KernelConfig()` selects the builtin W4A8 kernel and does not
require a compiler at runtime. A non-default policy is compiled once and cached
by content:

```python
from mscclpp.megamoe.jit import W4A8KernelConfig, compile_kernel

policy = W4A8KernelConfig(
    tile_n=128,
    load_stages=7,
    epilogue_warps=8,
    epilogue_registers=208,
    dispatch_chunk=4096,
    expert_major_tasks=True,
)
kernel = compile_kernel(policy)
moe = MegaMoE(config, communicator, fc1, fc1_scale, fc2, fc2_scale, kernel=kernel)
```

`tile_n` defaults to `128` and accepts `128`, `192`, or `256`. Dynamic N is
internal to every kernel: activation TMA descriptors select tighter sub-tile
loads for smaller blocks, and MMA rows round up to a multiple of 16. Other
policy knobs—including `load_stages`, `dispatch_chunk` (including `2560`),
`balanced_token_tiles`, `offload_output_store`, `spread_cluster_scheduling`,
and `bulk_reduce_combine`—are independently configurable across all supported
`tile_n` values.

JIT environment variables:

- `MSCCLPP_MEGAMOE_NVCC`: path to `nvcc` (>=13.0); defaults to `$CUDA_HOME/bin/nvcc`.
- `MSCCLPP_MEGAMOE_CUDA_INCLUDE_DIRS`: path-separated runtime include directories when compiler and runtime packages are installed separately.
- `MSCCLPP_MEGAMOE_CACHE_DIR`: directory for the content-addressed JIT cache.

`fixed_token_count=True` is intended for captured decode where every rank uses
the same token-row count; route masks may still differ.

Weight values and their E8M0 scales support three L2 cache policies:

| Policy | Configuration | L2 priority |
| --- | --- | --- |
| Static streaming (default) | Both cache flags false | Evict-first for every expert |
| Static retention | `cache_weights=True` | Normal for every expert |
| Adaptive retention | `adaptive_cache_weights=True` | Normal when total expert rows exceed `tile_n`; otherwise evict-first |

`cache_weights` and `adaptive_cache_weights` are mutually exclusive. Adaptive
selection uses the expert's total routed rows from all ranks and slots for the
current launch, not the current block's tail length. It reuses the final routing
cursors, adds no workspace, and selects the hint once per task outside the K
loop. The last block of a multi-block expert therefore retains normal priority.
Activation cache hints, tile sizes, task order, and synchronization are unchanged.
This option is independent of `expert_major_tasks` and disabled by default;
compare policies on the same workload before enabling it.

```python
kernel = compile_kernel(W4A8KernelConfig(adaptive_cache_weights=True))
```

Packaged exact-match W4A8 and W8A16 policies can be loaded with
`mscclpp.megamoe.resolve_moe_kernel_config` (or
`mscclpp.megamoe.profiles.resolve_moe_kernel_config`). Resident-grid results can
be loaded with `mscclpp.megamoe.resident_tuning.resolve_resident_tuning`.

JIT profile JSON is grouped by GPU model, for example `"GB300": {"entries": [...],
"provenance": {...}}`. Entries match on `weight_dtype` (`"mxfp4"` for W4A8,
default when omitted; `"mxfp8"` for W8A16) alongside workload shape. Resolution
automatically uses the current CUDA device name and never falls back to another
GPU's profiles. Offline callers can select a section explicitly with
`resolve_moe_kernel_config(config, device_name="GB300")`. Profiles use
`"version": 1` with required GPU-model sections.

The packaged GB300 EP32 profiles cover H4096/I6656, 32 local experts per GPU,
1024 global experts, top-8, and 32/64/128/256/512/1024 input tokens per rank
using N128 (`sm_margin=0`). The packaged GB200 EP32 profiles cover H4096/I6656,
4 local experts per GPU, 128 global experts, top-8, and large-batch ragged token
buckets (max_tokens 320, 640, and 1280) using `tile_n=192`, `load_stages=6`,
`dispatch_chunk=4096`, `balanced_token_tiles=True`, `offload_output_store=True`,
and `spread_cluster_scheduling=True`. Select packaged or external profiles with
`--moe-profile` in the benchmark. Resident-grid tuning metadata is separate from
the selectable JIT policies.

## Benchmark

Launch the unified MoE benchmark (`mscclpp_benchmark.moe_bench`) with `torchrun`:

```bash
torchrun --standalone --nproc-per-node=4 -m mscclpp_benchmark.moe_bench \
  --backend megamoe --weight-dtype mxfp4 --activation-dtype mxfp8 \
  --tokens 128 --hidden 4096 --intermediate 6656 --experts-per-rank 32 --top-k 8 \
  --sm-margin 0 --check
```

Use `--moe-profile` to select an exact packaged or external W4A8/W8A16 policy,
or pass `--autotune` (optionally with `--moe-profile-out <path>`) to search
policies online whenever no JSON profile entry matches. Use `--routing` (`balanced`,
`zipf`, `zipf_skewed`, `hot_experts`, or `lognormal` with `--lognormal-sigma`
and `--expert-placement balanced`) to benchmark skewed routing distributions.
Use `--activation-dtype fp8_static` with optional `--activation-scale` for
static-scaled FP8 E4M3 activations and FP8 combine, `--weight-dtype mxfp8
--activation-dtype bf16` for W8A16, or `--combine-route-weights` to apply
routing weights during combine rather than in FC1/FC2. To export a per-warp
Perfetto flame graph (`.json` or `.json.gz` for `ui.perfetto.dev`), compile with
`NVCC_APPEND_FLAGS=-DMSCCLPP_MEGAMOE_TRACE=1` (with any JIT policy) and pass
`--trace-out trace.json.gz`. See `python/mscclpp_benchmark/moe_bench/README.md`
for the full option list.
