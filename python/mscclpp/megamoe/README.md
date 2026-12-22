<!-- Copyright (c) Microsoft Corporation. -->
<!-- Licensed under the MIT License. -->

# MegaMoE

MegaMoE is an SM100-family routed SwiGLU expert implementation with BF16
inputs/outputs and CUDA IPC communication within each NVLink fabric. It supports
two weight/activation precision modes:

- **W4A8** (`weight_dtype="mxfp4"`, default): packed MXFP4 weights with
  dynamically quantized MXFP8 (`activation_dtype="mxfp8"`) or static-scaled FP8
  (`activation_dtype="fp8_static"`) activations.
- **W8A16** (`weight_dtype="mxfp8"`, `activation_dtype="bf16"`): FP8 E4M3
  weights with E8M0 K32 block scales and BF16 activations.

## Requirements

- NVIDIA SM100-family GPU
- CUDA toolkit and `nvcc` 13.0 or newer
- One rank per GPU in the same active NVLink fabric by default (up to 72 ranks)

Build with `-DMSCCLPP_BUILD_EXT_MEGAMOE=ON`. Single-fabric execution does not require
InfiniBand. Set `-DMSCCLPP_USE_IB=OFF` to build without it.

## Weights and configuration

`MegaMoEConfig` requires `hidden` and `intermediate` to be positive multiples
of 128. Constructing `MegaMoE` also requires a compiled kernel for that exact
pair of dimensions. Experts are partitioned contiguously across ranks.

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

Optional numerical alignment flags on `MegaMoEConfig` (both default to `False`):

- `swiglu_bf16_round=True`: round FC1 gate/up inputs and SwiGLU outputs through
  BF16 (`FP32 -> BF16 -> FP32`). For W4A8 (`mxfp8` / `fp8_static`), computes
  `up * (gate * rcp.approx.f32(1 + ex2.approx.ftz.f32(-gate * log2e)))` without
  FTZ on the reciprocal. For W8A16 (`bf16`), applies `fma.rn.ftz.f32(x, 1, 0)`
  before FC1/FC2 BF16 rounding and computes SwiGLU with non-FTZ `ex2.approx.f32`
  and `div.full.f32`.
- `mxfp8_quant_fast_math=True` (requires `activation_dtype="mxfp8"`): select E8M0
  block scales via CUDA `--use_fast_math` `ceilf(log2f(amax * (1 / 448)))` with
  `(254 - code) << 23` inverse scales and FTZ normalization multiplies, and clear
  E2M1 magnitude `0.5` weights at E8M0 scale code `1` (`±2^-127` FP32 subnormals)
  to signed zero during packing.

## Experimental inter-rack execution

Keep `ranks_per_rack=0` (default) for one fabric. It never selects InfiniBand
automatically. For multiple racks, build with `-DMSCCLPP_MEGAMOE_INTER_RACK=ON`
and `-DMSCCLPP_USE_IB=ON`. Each rank needs
[GPUNetIO](../../../docs/guide/gpunetio.md), GPUDirect RDMA and an
atomic-capable NIC. GPU ordinal *i* uses RDMA device *i* (0–7);
`MSCCLPP_HCA_DEVICES` controls the device list.

Set `ranks_per_rack` to the number of ranks in each active NVLink fabric.
Use equal contiguous rank blocks (1–72 ranks each, at most 256 total).
Construction checks NVML fabric IDs and rejects missing, mixed or repeated
fabrics. For example, on **two distinct 72-rank fabrics**:

```python
config = MegaMoEConfig(
    rank=rank, world_size=144, ranks_per_rack=72, max_tokens=128,
    hidden=4096, intermediate=6656, num_experts=1152, top_k=8,
)
```

Use routed W4A8 with MXFP8 activations, not static FP8, W8A16 or
`compute_only`. The builtin policy reserves a spare warp after dispatch.
Custom policies must leave at least one such warp and cannot use output
offload (including implicit offload with `tile_k >= 256` when the warp
layout permits it). Leave more than three resident CTAs per remote rack.
Pass a compatible policy directly to `MegaMoE`, or precompile it with
`compile_kernel(policy, ranks_per_rack=config.ranks_per_rack)`.
Network JIT requires the GPUNetIO headers and a matching rack size.

Ranks with equal positions in different racks exchange token rows and
routes over InfiniBand. Each remote rack returns a weighted BF16 sum per
token, which adds rounding error compared with single-rack execution.
With `combine_route_weights=True`, only local-rack routes defer weighting
to the final combine. The network path uses a separate combine rather than
`bulk_reduce_combine`. Inspect `moe.ranks_per_rack` for the validated size
and `moe.workspace_bytes["network"]` for the extra bytes on multiple racks.

Set these environment variables consistently before construction:

| Variable | Default | Meaning |
| --- | ---: | --- |
| `MSCCLPP_MEGAMOE_NET_QPS` | 4 | Queue pairs per remote rack (1–8) |
| `MSCCLPP_MEGAMOE_NET_CHUNK_TOKENS` | 64 | Maximum tokens per transfer (1–1048576) |
| `MSCCLPP_MEGAMOE_NET_LOCAL_LEAD` | 50 | Local experts scheduled first (0–100%) |
| `MSCCLPP_MEGAMOE_NET_MAX_MERGED_TILES` | 3 | Greedy merge limit in tiles (0–1048576) |

## Split busy experts on one fabric

For skewed routing, set `hybrid=True` in a W4A8 policy or its profile entry. This lets less busy
ranks process some rows of a busy expert. The decision depends on the current routes, including
during graph replay. It does not change the input tensors or the packed weight format.

Use 32 ranks, four experts per rank, top-8, hidden size 4096, intermediate size 6656 and MXFP8
activations. Leave `compute_only` and `combine_route_weights` off. Splitting is available at
`max_tokens` 80, 160, 320, 640 and 1280. Other single-fabric workloads, including capacity 40,
use the ordinary kernel. Eligible contexts reserve about 83 MiB per rank for expert copies,
plus space for an extra set of token tiles. Inter-rack execution rejects hybrid policies.

Pass a policy like this as `kernel=` on every rank:

```python
from mscclpp.megamoe.jit import W4A8KernelConfig

policy = W4A8KernelConfig(
    hybrid=True, tile_n=192, load_stages=6, balanced_token_tiles=True,
    offload_output_store=True,
)
```

Use static scheduling, variable token counts, two CTAs, two loaders and K128. Keep the default
warp counts and leave `expert_major_tasks` and `bulk_reduce_combine` off. For N256, use
`tile_n=256`, `load_stages=5`, `dispatch_chunk=2048` and `dispatch_stages=2`.

In a level-1 diagnostic trace, the first warp of CTA 0 reports `HelperRows` on the `Routing`
event for split-capable launches. It gives borrowed rows over total rows assigned to this rank.
Use an untraced build for timing.

## Load an existing JSON profile

`MegaMoE` uses the built-in kernel unless you pass `kernel=`. To reuse a profile
saved by `moe_bench --moe-profile-out` (not the `--json-output` benchmark report),
run this on each rank after selecting its CUDA device, before graph capture:

```python
from mscclpp.megamoe import MegaMoE, resolve_moe_kernel_config

policy = resolve_moe_kernel_config(config, profile_path="profiles.json")
moe = MegaMoE(config, communicator, fc1, fc1_scale, fc2, fc2_scale, kernel=policy)
output = moe(inputs, topk_ids, topk_weights)
```

Use the `MegaMoEConfig` and weights for your workload. The resolver returns a
`W4A8KernelConfig` for `weight_dtype="mxfp4"` or a `W8A16KernelConfig` for
`weight_dtype="mxfp8"`. Passing the policy directly to `MegaMoE` compiles or
reuses the cached kernel at construction time, without running autotuning.

Version 1 profiles group entries by GPU model. Within that GPU's section,
`weight_dtype`, `world_size`, `max_tokens`, `hidden`, `intermediate`,
`local_experts`, `top_k`, and `gate_up_clamp` (currently unclamped only) must
match exactly. If an entry omits `weight_dtype`, it defaults to `"mxfp4"`.
If no entry matches, the resolver raises `MoEKernelProfileMismatchError`.

Omit `profile_path` to use the packaged profile. For offline lookup, pass
`device_name` explicitly instead of querying CUDA.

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

For W4A8 and W8A16, set `balanced_token_tiles=True` and
`balanced_token_alignment=16` or `32` to align the non-final token tiles of a
multi-tile expert. The default is 32 rows, except for W4A8 N256, whose 240-row
cap requires 16. Stage 2 of autotuning compares greedy tiling with each valid
balanced alignment and saves the selected alignment in the profile JSON.

Set `dynamic_scheduling=True` in `W4A8KernelConfig` or `W8A16KernelConfig` to
let each cluster claim routed GEMM tasks from a GPU-local counter. A dedicated
warp resolves each task once and shares its 16-byte descriptor with the
consumer warps through a two-slot queue. The default is static grid-stride
scheduling. With either scheduler, single-fabric routed W4A8 interleaves FC1
and FC2 tasks for sufficiently large batches with at least four dispatch warps.
W8A16, smaller single-fabric batches and local/shared experts keep sequential
task ordering.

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

## Benchmark

To benchmark an existing profile, use `--moe-profile <path>` with the same
workload and rank count used for tuning. For example:

```bash
torchrun --standalone --nproc-per-node=4 -m mscclpp_benchmark.moe_bench \
  --backend megamoe --weight-dtype mxfp4 --activation-dtype mxfp8 \
  --tokens 128 --hidden 4096 --intermediate 6656 --experts-per-rank 32 --top-k 8 \
  --sm-margin 0 --moe-profile profiles.json --check
```

With `--moe-profile profiles.json` alone, a missing file or unmatched workload
is an error. On one fabric, add `--autotune --moe-profile-out profiles.json`
to search on a miss and save the result for the next run. For inter-rack
execution, supply a compatible profile or use the built-in kernel. Omit
both `--moe-profile` and `--autotune` to benchmark the built-in kernel.

Use `--routing` (`balanced`, `zipf`, `zipf_skewed`, `hot_experts`, or
`lognormal` with `--lognormal-sigma`
and `--expert-placement balanced`) to benchmark skewed routing distributions.
Use `--activation-dtype fp8_static` with optional `--activation-scale` for
static-scaled FP8 E4M3 activations and FP8 combine, `--weight-dtype mxfp8
--activation-dtype bf16` for W8A16, or `--combine-route-weights` to apply
routing weights during combine rather than in FC1/FC2. To export a per-warp
Perfetto flame graph (`.json` or `.json.gz` for `ui.perfetto.dev`), compile with
`NVCC_APPEND_FLAGS=-DMSCCLPP_MEGAMOE_TRACE=1` (with any JIT policy) and pass
`--trace-out trace.json.gz`. See `python/mscclpp_benchmark/moe_bench/README.md`
for the full option list.
