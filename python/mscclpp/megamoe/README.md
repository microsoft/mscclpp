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

Build with `-DMSCCLPP_BUILD_EXT_MEGAMOE=ON`. For a multi-node run, build one
wheel and distribute it unchanged to every node. Use the same compiler paths,
versions, flags and CUDA driver version for JIT compilation. All ranks must
use the same kernel ID. Building a wheel independently on each node can
produce different IDs even with identical source and policy.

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

Pass these canonical tensors to `MegaMoE` and `update_weights`. Even for MXFP4,
the four buffers from `weight_views()` use an internal packed layout, not the
canonical input layout.
Copy all four slices of an expert together only between ranks using the same
build, workload configuration and policy. Equal sizes do not guarantee the
same layout. Repack from canonical weights when switching policies.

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

Construction is collective and must happen outside CUDA Graph capture.
Use the same configuration and policy on all ranks except for `rank`:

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

## Split busy experts on one fabric

When routing is uneven, less busy ranks can process some of a busy expert's rows.
This is **off by default**. Set `hybrid=True` in a W4A8 policy on every rank.
MegaMoE decides how much work to share from the current routes on each call,
including graph replays. It may share none. Expert ownership does not change.

Splitting requires all of the following:

- One NVLink fabric, 32 ranks, 128 experts (four per rank) and `top_k=8`.
- `hidden=4096`, `intermediate=6656`, MXFP4 weights and MXFP8 activations.
  Leave `activation_scale` unset and `compute_only` and `combine_route_weights` false.
- A per-rank **capacity** (`max_tokens`) of 80, 160, 320, 640 or 1280.
  Capacity 40 also qualifies with the [striped policy](#opt-in-to-packed-routing-on-one-fabric)
  and default numerical settings.
  Live row counts can vary. Every rank participates, even with zero rows.

An eligible context reserves about **83 MiB per rank** for an incoming expert
copy and a private copy for tracking weight changes, plus extra token workspace.
This is in addition to the rank's own weights, even when no rows move.
Other valid W4A8 workloads run without splitting or that reservation.
W8A16 rejects hybrid policies.

On each rank, select the local GPU and use its weights for four experts.
Pass the same policy to `MegaMoE` with your 32-rank communicator before graph
capture. This example allows up to 320 input rows per rank.

```python
from mscclpp.megamoe import MegaMoE, MegaMoEConfig
from mscclpp.megamoe.jit import W4A8KernelConfig

config = MegaMoEConfig(
    rank=rank, world_size=32, max_tokens=320,
    hidden=4096, intermediate=6656, num_experts=128, top_k=8,
)
policy = W4A8KernelConfig(
    hybrid=True, tile_n=192, load_stages=6, balanced_token_tiles=True,
    offload_output_store=True,
)
moe = MegaMoE(config, communicator, fc1, fc1_scale, fc2, fc2_scale, kernel=policy)
output = moe(inputs, topk_ids, topk_weights)
```

For a [JSON profile](#load-an-existing-json-profile), put `"hybrid": true` in the
matching W4A8 entry's `config`, not its `match`. Invalid flag combinations raise
`ValueError`. If you change the example policy, keep these constraints:

- Set `balanced_token_tiles` and `offload_output_store` to true. Use `tile_n=192`
  or `256`. For 256, one configuration is `load_stages=5`, `dispatch_chunk=2048`
  and `dispatch_stages=2`.
- Keep `tile_k=128`, `cluster_size=2`, `load_warps=2`, `num_warps=16`,
  `dispatch_warps=4`, `epilogue_warps=4` and `epilogue_tokens=32`.
- Leave `fixed_token_count`, `dynamic_scheduling`, `expert_major_tasks` and
  `bulk_reduce_combine` false.

### Check whether work moved

For W4A8, `moe.kernel_config` is the requested policy. Read
`moe.effective_kernel_config` or the benchmark's `metadata.kernel_config`:

- `hybrid` (bool) is true if the policy requested splitting.
- `split_eligible` (bool) says whether this context can split experts.
- `routing_mode` describes how routes are exchanged: `ordinary`, `striped` or
  `panelized`. Ordinary routing can still split eligible experts.

Eligible calls may move no rows. To check a particular call, inspect
the `Routing` event for CTA 0, warp 0 on each rank in a [level-1 trace](#benchmark).
For example, `HelperRows` of `576/960` means 576 of the 960 rows assigned to
this rank belong to another rank's expert (three full N192 tiles). A missing
field is not a zero count.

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
Use a negative `gate_up_clamp` in Python and `"gate_up_clamp": "negative"` in JSON.
If no entry matches, the resolver raises `MoEKernelProfileMismatchError`.

Omit `profile_path` to use the packaged profile. For offline lookup, pass
`device_name` explicitly instead of querying CUDA.

The packaged GB200 profile covers only capacities 320, 640 and 1280. It does
not enable splitting. Use a separate external file for hybrid entries.
Strict v1 readers that predate `hybrid` reject the entire file if any entry
contains this key, even when false or unrelated to the requested workload.

A profile selects a policy, not a fixed implementation. Recheck eligibility
and workspace requirements when changing releases.

### Opt in to packed routing on one fabric

Pass [`examples/megamoe/gb200_ep32_hybrid.json`](../../../examples/megamoe/gb200_ep32_hybrid.json)
as `profile_path` on every rank. Use the [hybrid workload](#split-busy-experts-on-one-fabric)
with a negative `gate_up_clamp`. With both numerical flags off, choose by
**capacity**, not the live row count:

| `max_tokens` | `tile_n` | `balanced_token_alignment` | `dispatch_chunk` | `dispatch_stages` | Routing and splitting |
| --- | --- | --- | --- | --- | --- |
| 40 | 192 | 32 | 4096 | 1 | `striped`, 32-row chunks with a partial tail |
| 80 | 192 | 32 | 4096 | 1 | `striped`, whole tiles |
| 160, 640 | 192 | 32 | 2048 | 2 | `panelized`, whole tiles |
| 320, 1280 | 256 | 16 | 2048 | 1 | `panelized`, whole tiles |

In addition to the hybrid constraints, use `load_stages=6`, `activation_stages=0`
or `6` (equal rings), `spread_cluster_scheduling=True`, `transfer_registers=128`
and both weight-cache flags off. Keep `epilogue_registers=224` in the policy.
For striped routing, `moe.kernel_config.epilogue_registers` remains 224 while
`moe.effective_kernel_config["epilogue_registers"]` and the benchmark's
`metadata.kernel_config.epilogue_registers` report 192.

At capacity 320, the example uses the same N256 policy as capacity 1280:
up to 240 live rows per tile and one dispatch stage. The two-stage N192
policy shown for 640 also supports panelized weights at 320. Both panel
policies support either or both numerical flags. A shallower activation
ring uses ordinary weight storage and can still split eligible experts.

At 40 and 80, the 4096-byte policy keeps ordinary weight storage. Helpers
locate their own rows from the packed IDs. This requires `swiglu_bf16_round`
and `mxfp8_quant_fast_math` both false. With either flag enabled or a shallower
activation ring, this policy uses ordinary routing: no replica at 40 and
ordinary splitting at 80. The 2048-byte N192 policy can also use panelized
weights at 40 and 80, with no replica at 40 and splitting allowed at 80.

**Check capacity 40 when upgrading.** A 4096-byte hybrid profile that used
no replica on a release without striped routing can now reserve space and
split experts. Set `hybrid=False` to opt out.

## Kernel policy and JIT

The default `W4A8KernelConfig()` selects the builtin W4A8 kernel and does not
require a compiler at runtime. A non-default policy is compiled once and cached
by content:

```python
from mscclpp.megamoe.jit import W4A8KernelConfig, compile_kernel

policy = W4A8KernelConfig(
    tile_n=128,
    load_stages=7,
    transfer_registers=64,
    epilogue_warps=8,
    epilogue_registers=208,
    dispatch_chunk=4096,
    expert_major_tasks=True,
)
kernel = compile_kernel(policy)
moe = MegaMoE(config, communicator, fc1, fc1_scale, fc2, fc2_scale, kernel=kernel)
```

`tile_n` defaults to `128` and accepts `128`, `192`, `208`, or `256`. Dynamic N is
internal to every kernel: activation TMA descriptors select tighter sub-tile
loads for smaller blocks, and MMA rows round up to a multiple of 16. Other
policy knobs—including `load_stages`, `dispatch_chunk` (including `2560`),
`balanced_token_tiles`, `offload_output_store`, `spread_cluster_scheduling`,
and `bulk_reduce_combine`—are independently configurable across all supported
`tile_n` values.
[Hybrid policies](#split-busy-experts-on-one-fabric) require N192 or N256.

For W4A8, `activation_stages` can make the activation ring shallower than the
`load_stages` weight ring. The default, 0, keeps them equal; a smaller ring
needs `load_warps=2`. The freed shared memory lets N208 tiles keep seven weight
stages:

```python
policy = W4A8KernelConfig(
    tile_n=208,
    load_stages=7,
    activation_stages=6,
    dispatch_chunk=2048,
    balanced_token_tiles=True,
)
```

Autotuning considers N208 and can try `activation_stages` below `load_stages`
for tiles above N128. The search does not enable `hybrid`.

For W4A8 and W8A16, set `balanced_token_tiles=True` and
`balanced_token_alignment=16` or `32` to align the non-final token tiles of a
multi-tile expert. The default is 32 rows. W4A8 N208 and N256 (with a 240-row
cap for N256) require 16. Stage 2 of autotuning compares greedy tiling with each
valid balanced alignment and saves the selected alignment in the profile JSON.

Set `dynamic_scheduling=True` in `W4A8KernelConfig` or `W8A16KernelConfig` to
let each cluster claim routed GEMM tasks from a GPU-local counter. A dedicated
warp resolves each task once and shares its 16-byte descriptor with the
consumer warps through a two-slot queue. The default is static grid-stride
scheduling. With either scheduler, routed W4A8 can interleave FC1 and FC2
for sufficiently large batches with at least four dispatch warps. W8A16
runs FC1 and FC2 sequentially.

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
| Adaptive retention | `adaptive_cache_weights=True` | Normal above one tile; otherwise evict-first |

`cache_weights` and `adaptive_cache_weights` are mutually exclusive. Adaptive
selection counts all rows assigned to the expert on this rank for the current
call, not just the rows in the final tile. Within ordinary routing, changing
the cache policy does not change tile sizes or task order. Adaptive retention
is independent of `expert_major_tasks` and disabled by default.

Enabling either cache flag disables striped and panelized routing. Switching
to ordinary routing can change task order, weight layout and replica allocation.
In particular, capacity 40 no longer reserves a replica.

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
is an error. Add `--autotune --moe-profile-out profiles.json` to search on a
miss and save the result for the next run. Omit both `--moe-profile` and
`--autotune` to benchmark the built-in kernel.

Use `--routing` (`balanced`, `zipf`, `zipf_skewed`, `hot_experts`, or
`lognormal` with `--lognormal-sigma`
and `--expert-placement balanced`) to benchmark skewed routing distributions.
Use `--activation-dtype fp8_static` with optional `--activation-scale` for
static-scaled FP8 E4M3 activations and FP8 combine, `--weight-dtype mxfp8
--activation-dtype bf16` for W8A16, or `--combine-route-weights` to apply
routing weights during combine rather than in FC1/FC2. The latter disables
expert splitting.

For a Perfetto trace, set `NVCC_APPEND_FLAGS=-DMSCCLPP_MEGAMOE_TRACE=1` before
compiling a non-default JIT policy and pass `--trace-out trace.json.gz`.
Open the file in `ui.perfetto.dev`. Use an untraced build for timing.
See [MegaMoE benchmark options](../../mscclpp_benchmark/moe_bench/README.md#megamoe-options)
for profile selection, capacity and report fields.
