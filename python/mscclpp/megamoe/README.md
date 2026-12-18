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
  BF16 (`FP32 -> BF16 -> FP32`) and compute `up * (gate * rcp.approx.f32(1 + exp(-gate)))`
  without FTZ on the reciprocal.
- `mxfp8_quant_fast_math=True` (requires `activation_dtype="mxfp8"`): select E8M0
  block scales via CUDA `--use_fast_math` `ceilf(log2f(amax * (1 / 448)))` with
  `(254 - code) << 23` inverse scales and FTZ normalization multiplies, and clear
  E2M1 magnitude `0.5` weights at E8M0 scale code `1` (`±2^-127` FP32 subnormals)
  to signed zero during packing.

## Load an existing JSON profile

`MegaMoE` uses the built-in kernel unless you pass `kernel=` or enable
[C2C replicas](#c2c-replicas-for-eplb). To reuse a profile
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
scheduling. With either scheduler, routed W4A8 and W8A16 interleave FC1 and
FC2 tasks for sufficiently large batches with at least four dispatch warps.
Smaller batches and local/shared experts keep sequential task ordering.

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

## C2C replicas for EPLB

`ExpertSlot` owns **one shared GPU weight buffer** per rank. `slot.register()`
returns a `Replica` handle, initially empty. Calling `replica.set_weights(...)`
installs that handle's packed weights in pinned host memory. `MegaMoE.forward()`
automatically triggers the transfer into the shared buffer.

Both routed W4A8 (MXFP8 or static FP8 activations) and W8A16 use the same
interface. Use a separate slot for each packed weight layout. Local shared
experts and `compute_only` are not supported. Without a slot, the existing
kernel selection and dispatch IDs are unchanged.

### Construct once per rank

Keep `config.num_experts` and all four weight tensors at their **home** sizes.
Register once per independent weight source, not once per rebalance. EPLB
owns the mapping from model layers to handles. Source IDs are rank-local;
only collective `MegaMoE` construction and forward order must agree across
ranks. Pass a handle on every rank, even if it has no local assignment.

```python
import torch
from mscclpp.megamoe import ExpertSlot, MegaMoE

# layer_weights holds one (fc1, fc1_scale, fc2, fc2_scale) tuple per layer.
slot = ExpertSlot(config)
replicas = [slot.register() for _ in layer_weights]
layers = [
    MegaMoE(config, communicator, *weights, replica=replica)
    for weights, replica in zip(layer_weights, replicas)
]
```

The constructor selects the slot-enabled JIT module automatically. To reuse
a tuning profile, pass its policy as `kernel=policy`. To compile offline,
use `compile_kernel(policy, expert_slot=True)` instead. This option is
independent of the scheduling policy and requires no profile changes.

### Install a placement at rebalance

1. Finish outstanding forwards on all ranks. Move home weights first.
2. For each planned replica, send the four **packed** `uint8` slices from
   the new home to the receiving rank using the application's existing P2P
   exchange. Keep the order `(fc1, fc1_scale, fc2, fc2_scale)`. Do not send
   canonical checkpoint tensors or another backend's packing.
3. On the receiver, wait for the exchange and install the snapshot. Clear
   removed assignments with `None`. Publish the new maps on all ranks only
   after the corresponding weights are installed.

```python
# On the home rank: send these slices, one per weight kind.
send = tuple(view[home_local_id] for view in layers[layer_id].weight_views())

# On the receiving rank: fill these buffers via EPLB's P2P exchange.
recv = tuple(torch.empty(n, dtype=torch.uint8, device=slot.device) for n in slot.weight_bytes)
# After receive completion:
replicas[layer_id].set_weights(recv)
# On a later rebalance, if this rank no longer serves the layer:
replicas[layer_id].set_weights(None)
```

`set_weights` is a synchronous **rebalance** operation, not a forward call.
It drains prior uses and copies the slices into pinned host memory. The receive
buffers can then be reused. Clearing weights frees the snapshot, not the
registration. Updating the same handle preserves its source ID and does not
require graph recapture. The context retains the handle as `moe.replica`.
A snapshot is independent of
`update_weights()` and in-place migration; refresh it when its source changes.
The slot does not replace the planner's temporary migration buffers.

### Route a batch

For `E = config.local_experts`, both maps use `stride = layers[layer_id].dispatch_stride`
(`E + 1`). Home expert `j` on rank `r` is `r * stride + j`; the replica on
that rank is `r * stride + E`. Keep `-1` masked. If the planner already uses
this stride, pass its IDs directly; **do not widen them twice**.

```python
# Allocate once. Update this scalar in place before replay, consistently across EP ranks.
enabled = torch.tensor(True, device=slot.device)

# Inside forward/capture: home_ids and replica_ids are int32 [T, top_k] physical IDs.
ids = torch.where(enabled, replica_ids, home_ids)
output = layers[layer_id](inputs, ids, topk_weights, replica_enabled=enabled)
```

When `enabled` is false, use home IDs only. Omitting the flag enables every
installed assignment. A rank without an assignment never posts for that layer.
Sending routes to a disabled or unassigned slot is invalid. Keep the layers,
slot, flag and graph buffers alive; update captured IDs or maps **in place**.
Serialize all users of a slot, including replays. Use separate slots for
concurrent streams. There is no built-in batch threshold.

### What runs on each forward

All handles sharing an `ExpertSlot` use one channel, FIFO, host proxy
and copy stream. Each `put` selects the pinned source by its registration ID.
Both byte offsets are zero: the transfer starts at the beginning of that
source and writes to the beginning of the same HBM slot.

`Replica::launchTransfer` launches the standalone `triggerC2CTransfer`
kernel on the MoE stream. It uses PDL to let quantization (W4A8) or routing
(W8A16) start while it posts `BasePortChannelDeviceHandle::put()`. The host proxy submits
FC1 and FC2 copies on a separate stream and publishes each completion in
order. Only a weight load for the extra ID waits for its projection's ticket.
The trigger does not reserve an SM or prequeue transfers for future layers.

An enabled local assignment issues one request even if the layer receives no
routes. `slot.submitted` counts submissions, not completions. The HBM slot
and each assigned layer's pinned snapshot cost `sum(slot.weight_bytes)` bytes
each, excluding metadata and routing workspace.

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
routing weights during combine rather than in FC1/FC2. To export a per-warp
Perfetto flame graph (`.json` or `.json.gz` for `ui.perfetto.dev`), compile with
`NVCC_APPEND_FLAGS=-DMSCCLPP_MEGAMOE_TRACE=1` (with any JIT policy) and pass
`--trace-out trace.json.gz`. See `python/mscclpp_benchmark/moe_bench/README.md`
for the full option list.
