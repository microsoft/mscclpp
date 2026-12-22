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

- NVIDIA SM100-family GPU (compute capability 10.0, 10.3 or 10.7)
- CUDA toolkit and `nvcc` 13.0 or newer
- One rank per GPU in the same active NVLink fabric by default (up to 72 ranks)

Build with `-DMSCCLPP_BUILD_EXT_MEGAMOE=ON`. Single-fabric execution does not require
InfiniBand. Set `-DMSCCLPP_USE_IB=OFF` to build without it. For uneven routing,
you can [split busy experts on one fabric](#split-busy-experts-on-one-fabric).
To connect multiple fabrics, see [Inter-rack execution](#inter-rack-execution).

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

By default, every rank uses the built-in kernel on one fabric. Construct the context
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
  The actual number of input rows can vary by rank and call.

An eligible hybrid context reserves about **83 MiB per rank** for expert copies
plus extra token workspace, even if no work moves. Other valid single-fabric W4A8
workloads, including capacity 40, run without splitting or that reservation.
W8A16 and [inter-rack execution](#inter-rack-execution) reject hybrid policies.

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

W4A8 accepts `tile_n=128` (default), `192` or `256`. You can also configure
`load_stages`, `dispatch_chunk` (including `2560`), `balanced_token_tiles`,
`offload_output_store`, `spread_cluster_scheduling` and `bulk_reduce_combine`.
[Hybrid](#split-busy-experts-on-one-fabric) and [inter-rack](#inter-rack-execution)
policies have additional constraints.

For W4A8 and W8A16, set `balanced_token_tiles=True` and
`balanced_token_alignment=16` or `32` to align the non-final token tiles of a
multi-tile expert. The default is 32 rows, except for W4A8 N256, whose 240-row
cap requires 16. Autotuning compares greedy tiling with each valid balanced
alignment. Saved profiles include the selected alignment.

W4A8 and W8A16 use static scheduling by default. Set `dynamic_scheduling=True`
to assign work as resources become available. With either scheduler,
single-fabric routed W4A8 can overlap FC1 and FC2 on large batches when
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
profile or unmatched workload is an error without autotuning. On one fabric,
add `--autotune --moe-profile-out profiles.json` to search on a miss and save
the result. For multiple racks, use a compatible profile or the built-in kernel.

Use `--routing` (`balanced`, `zipf`, `zipf_skewed`, `hot_experts`, or
`lognormal` with `--lognormal-sigma` and `--expert-placement balanced`)
to compare routing distributions. Use `--activation-dtype fp8_static` with
optional `--activation-scale` for static FP8 activations and FP8 combine,
or `--weight-dtype mxfp8 --activation-dtype bf16` for W8A16. On one fabric,
`--combine-route-weights` applies routing weights during combine and
disables expert splitting.

For a Perfetto trace, set `NVCC_APPEND_FLAGS=-DMSCCLPP_MEGAMOE_TRACE=1` before
compiling a non-default JIT policy and pass `--trace-out trace.json.gz`.
Open the file in `ui.perfetto.dev`. Use an untraced build for timing.
See [MegaMoE benchmark options](../../mscclpp_benchmark/moe_bench/README.md#megamoe-options)
for profile selection, capacity and report fields.

## Inter-rack execution

Use InfiniBand to connect distinct NVLink fabrics. This is **off by default**:
`ranks_per_rack=0` or `ranks_per_rack=world_size` requires a single fabric.
MegaMoE never switches to InfiniBand automatically.

- In addition to the [standard requirements](#requirements), build with
  `-DMSCCLPP_MEGAMOE_INTER_RACK=ON` and `-DMSCCLPP_USE_IB=ON`. Each rank needs
  [GPUNetIO](../../../docs/guide/gpunetio.md#requirements), GPUDirect RDMA and
  a NIC with RDMA atomics. GPU ordinal *i* selects RDMA device *i* (0–7).
  Use `MSCCLPP_HCA_DEVICES` to specify a comma-separated device list in GPU order.
- Set the same positive `ranks_per_rack` on every rank. It must divide `world_size`
  and be smaller than it. Use at most 72 ranks per rack and 256 ranks total.
  Each contiguous rank block must occupy one distinct active NVLink fabric.
  If construction rejects the topology, check NVML fabric readiness and rank order.
- Use routed W4A8 with MXFP8 activations. Static FP8, W8A16, `compute_only` and
  `hybrid` are not supported. The upper limit is 32,768 experts per rank;
  the selected kernel's memory requirements can lower it.

For example, on two fabrics with ranks 0–15 and 16–31, start with the built-in
kernel. Use the same weights and routing format as in the single-fabric example.

```python
from mscclpp.megamoe import MegaMoE, MegaMoEConfig

config = MegaMoEConfig(
    rank=rank, world_size=32, ranks_per_rack=16, max_tokens=320,
    hidden=4096, intermediate=6656, num_experts=128, top_k=8,
)
moe = MegaMoE(config, communicator, fc1, fc1_scale, fc2, fc2_scale)
```

Check `moe.ranks_per_rack` for the validated size (`world_size` on one fabric).
Only multi-rack contexts report `moe.workspace_bytes["network"]`, the extra
memory in bytes.

**Rounding:** Each remote rack returns a weighted BF16 sum per token. Results can
differ from single-fabric execution. With `combine_route_weights=True`, only local
routes defer weighting to the final combine. `bulk_reduce_combine` has no effect
across racks.

### Custom policies and settings

Pass a compatible policy as `kernel=` or precompile it with
`compile_kernel(policy, ranks_per_rack=config.ranks_per_rack)`. Network JIT requires
the GPUNetIO headers. Recompile for a different rack size. If construction rejects
a custom policy, omit `kernel=` or check these limits:

- Set `offload_output_store=False` and ensure
  `num_warps > epilogue_warps + 4 + dispatch_warps`. With the default warp
  counts and `epilogue_tokens=32`, use `tile_k=128`. Larger K tiles implicitly
  enable output offload, which inter-rack execution rejects.
- Each rank needs more than three resident thread blocks (CTAs) per remote rack.
  If too few fit, reduce `sm_margin` or use fewer racks.

Set these optional variables consistently before construction. Set the merge limit
to zero to keep local and remote rows separate when using greedy tiling.

| Variable | Default | Meaning |
| --- | ---: | --- |
| `MSCCLPP_MEGAMOE_NET_QPS` | 4 | Queue pairs per remote rack (1–8) |
| `MSCCLPP_MEGAMOE_NET_CHUNK_TOKENS` | 64 | Maximum rows per transfer (1–1,048,576) |
| `MSCCLPP_MEGAMOE_NET_LOCAL_LEAD` | 50 | Share of experts with local rows first (0–100%) |
| `MSCCLPP_MEGAMOE_NET_MAX_MERGED_TILES` | 3 | Greedy merge limit in tiles (0–1,048,576) |
