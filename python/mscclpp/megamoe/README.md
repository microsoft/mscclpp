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

- NVIDIA SM100-family GPU (compute capability 10.0, 10.3 or 10.7)
- CUDA toolkit and `nvcc` 13.0 or newer
- One rank per GPU in the same active NVLink fabric (up to 72 ranks)

Build with `-DMSCCLPP_BUILD_EXT_MEGAMOE=ON`. For uneven routing, you can
[split busy experts on one fabric](#split-busy-experts-on-one-fabric).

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

By default, every rank uses the built-in kernel. Construct the context
collectively outside CUDA Graph capture. Use the same configuration and policy
on all ranks except for `rank`:

```python
from mscclpp.megamoe import MegaMoE

moe = MegaMoE(config, communicator, fc1, fc1_scale, fc2, fc2_scale)
output = moe(inputs, topk_ids, topk_weights)
```

`inputs` and outputs are BF16. Routing IDs are int32; `-1` masks an unused slot.
Routing weights are float32. For `T` input rows, use `inputs` of shape `[T, hidden]`
and routing IDs and weights of shape `[T, top_k]`. Every rank must participate
in the same order, even with zero rows. Keep `T` at or below `max_tokens`.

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
including graph replays. It may share none. The input and weight formats stay the same.

Splitting requires all of the following:

- One NVLink fabric, 32 ranks, 128 experts (four per rank) and `top_k=8`.
- `hidden=4096`, `intermediate=6656`, MXFP4 weights and MXFP8 activations.
  Leave `activation_scale` unset and `compute_only` and `combine_route_weights` false.
- A per-rank **capacity** (`max_tokens`) of 80, 160, 320, 640 or 1280.
  Capacity 40 also qualifies with the [striped policy](#opt-in-to-packed-routing-on-one-fabric)
  and default numerical settings. The actual input row count can vary by rank and call.

An eligible hybrid context reserves about **83 MiB per rank** for expert copies
plus extra token workspace, even if no work moves. Other valid W4A8 workloads
run without splitting or that reservation.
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

`moe.kernel_config.hybrid` shows the requested policy, not whether work moved.
In a [level-1 trace](#benchmark), open the `Routing` event for CTA 0, warp 0 on
each rank. `HelperRows` shows how many assigned rows belong to another rank's
expert. For example, `16/120` means 16 of 120 rows. A missing field is not a
zero count.

## Load an existing JSON profile

Passing a policy directly does not require a profile. To reuse a profile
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

Profiles group entries by GPU model. The entry must match `weight_dtype`,
`world_size`, `max_tokens`, `hidden`, `intermediate`, `local_experts` and
`top_k` exactly. Profiles require an unclamped activation: a negative
`gate_up_clamp` in Python and `"gate_up_clamp": "negative"` in JSON.
If an entry omits `weight_dtype`, it defaults to `"mxfp4"`.
If no entry matches, the resolver raises `MoEKernelProfileMismatchError`.
Choose a matching entry or omit `kernel=` to use the built-in kernel.
A match alone does not enable splitting: `hybrid` defaults to false.

Omit `profile_path` to use the packaged profile. For offline lookup, pass
`device_name` explicitly instead of querying CUDA.

### Opt in to packed routing on one fabric

Pass [`examples/megamoe/gb200_ep32_hybrid.json`](../../../examples/megamoe/gb200_ep32_hybrid.json)
as `profile_path` on every rank. This GB200 example is separate from the
packaged profile. Use the [hybrid workload](#split-busy-experts-on-one-fabric)
with MXFP8 activations, a negative `gate_up_clamp` and scores applied before
combine. Choose by **capacity**, not the live row count:

| `max_tokens` | `tile_n` | `balanced_token_alignment` | `dispatch_chunk` | `dispatch_stages` | Routing and splitting |
| --- | --- | --- | --- | --- | --- |
| 40 | 192 | 32 | 4096 | 1 | Striped IDs, 32-row chunks with a partial tail |
| 80 | 192 | 32 | 4096 | 1 | Striped IDs, whole tiles |
| 160, 640 | 192 | 32 | 2048 | 2 | Panelized weights, whole tiles |
| 320, 1280 | 256 | 16 | 2048 | 1 | Panelized weights, whole tiles |

In addition to the hybrid constraints, use `load_stages=6`, `activation_stages=0`
or `6` (equal rings), `spread_cluster_scheduling=True`, `transfer_registers=128`,
`epilogue_registers=224` and both weight-cache flags off.

At capacity 320, the example uses the same N256 policy as capacity 1280:
up to 240 live rows per tile and one dispatch stage. The two-stage N192
policy shown for 640 also supports panelized weights at 320. Both panel
policies support either or both numerical flags. A shallower activation
ring uses ordinary weight storage and can still split eligible experts.

At 40 and 80, the 4096-byte policy keeps ordinary weight storage. Helpers
locate their own rows from the packed IDs. This requires `swiglu_bf16_round`
and `mxfp8_quant_fast_math` both false. With either flag enabled or a shallower
activation ring, this policy uses ordinary routing: no replica at 40 and
ordinary splitting at 80. The 2048-byte N192 policy still uses panelized
weights at both 40 and 80, with no replica at 40 and splitting at 80.

Pass canonical weights to construction and `update_weights` as usual.
`weight_views()` exposes contiguous, self-contained expert slices, not a
portable weight format. Copy all four slices together between ranks using
the same workload configuration and kernel policy. Equal buffer sizes do
not imply compatible byte order; repack from canonical weights when changing
policies.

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

W4A8 accepts `tile_n=128` (default), `192`, `208` or `256`. Dynamic N is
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

W4A8 and W8A16 use static scheduling by default. Set `dynamic_scheduling=True`
to assign work as resources become available. With either scheduler,
routed W4A8 can overlap FC1 and FC2 on large batches when
`dispatch_warps >= 4`. W8A16 runs FC1 and FC2 sequentially.

JIT environment variables:

- `MSCCLPP_MEGAMOE_NVCC`: path to `nvcc` (>=13.0); defaults to `$CUDA_HOME/bin/nvcc`.
- `MSCCLPP_MEGAMOE_CUDA_INCLUDE_DIRS`: path-separated runtime include directories
  when the compiler and runtime packages are installed separately.
- `MSCCLPP_MEGAMOE_CACHE_DIR`: directory for the content-addressed JIT cache.

`fixed_token_count=True` is intended for captured decode where every rank uses
the same token-row count; route masks may still differ.

Weight values and their E8M0 scales support three L2 cache policies:

| Policy | Configuration | L2 priority |
| --- | --- | --- |
| Static streaming (default) | Both cache flags false | Evict-first for every expert |
| Static retention | `cache_weights=True` | Normal for every expert |
| Adaptive retention | `adaptive_cache_weights=True` | Normal above one tile; else evict-first |

Use at most one of `cache_weights` and `adaptive_cache_weights`. Adaptive
selection counts all rows assigned to the expert on this rank for the current
call, not just the rows in the final tile. Changing the cache policy does not
change tile sizes or task order.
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

Omit both `--moe-profile` and `--autotune` for the built-in kernel. A missing
profile or unmatched workload is an error without autotuning.
Add `--autotune --moe-profile-out profiles.json` to search on a miss and save
the result.

Use `--routing` (`balanced`, `zipf`, `zipf_skewed`, `hot_experts`, or
`lognormal` with `--lognormal-sigma` and `--expert-placement balanced`)
to compare routing distributions. Use `--activation-dtype fp8_static` with
optional `--activation-scale` for static FP8 activations and FP8 combine,
or `--weight-dtype mxfp8 --activation-dtype bf16` for W8A16.
`--combine-route-weights` applies routing weights during combine and
disables expert splitting.

For a Perfetto trace, set `NVCC_APPEND_FLAGS=-DMSCCLPP_MEGAMOE_TRACE=1` before
compiling a non-default JIT policy and pass `--trace-out trace.json.gz`.
Open the file in `ui.perfetto.dev`. Use an untraced build for timing.
See [MegaMoE benchmark options](../../mscclpp_benchmark/moe_bench/README.md#megamoe-options)
for profile selection, capacity and report fields.
