<!-- Copyright (c) Microsoft Corporation. -->
<!-- Licensed under the MIT License. -->

# MegaMoE

MegaMoE is an SM100-family routed SwiGLU expert implementation with BF16
inputs/outputs, CUDA IPC communication within an NVLink rack, and InfiniBand
communication across racks. It supports two weight/activation precision modes:

- **W4A8** (`weight_dtype="mxfp4"`, default): packed MXFP4 weights with
  dynamically quantized MXFP8 (`activation_dtype="mxfp8"`) or static-scaled FP8
  (`activation_dtype="fp8_static"`) activations.
- **W8A16** (`weight_dtype="mxfp8"`, `activation_dtype="bf16"`): FP8 E4M3
  weights with E8M0 K32 block scales and BF16 activations.

## Requirements

- NVIDIA SM100-family GPU
- CUDA toolkit and `nvcc` 13.0 or newer
- One rank per GPU; ranks of a rack share an active NVLink fabric
- For more than one rack: InfiniBand with GPUDirect RDMA on every rank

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
Tokens with no active routes produce zero output, including single-rank top-1
execution. Routing weights are float32.

## Inter-rack execution

Ranks are grouped into contiguous racks of `ranks_per_rack` ranks (at most 72).
Peers in the local rack keep the direct CUDA IPC path; peers in other racks are
reached over InfiniBand through device-mode MSCCL++ port channels backed by DOCA
GPUNetIO: GPU threads post the RDMA writes and atomics and ring the NIC doorbell
themselves, so no host proxy thread is involved. This requires MSCCL++ built with
the GPUNetIO backend (the default for CUDA builds with InfiniBand; see
`docs/guide/gpunetio.md`). Up to 256 ranks are supported.

```python
config = MegaMoEConfig(
    rank=rank, world_size=144, max_tokens=128, hidden=4096, intermediate=6656,
    num_experts=1152, top_k=8, ranks_per_rack=72,
)
```

`ranks_per_rack=0` (the default) detects racks from the NVLink fabric reported by
NVML: a rack is rank 0's fabric when every fabric is a contiguous rank block of the
same size, and a single rank when no fabric is active. An explicit value smaller
than a fabric routes the remaining fabric peers over InfiniBand, which is useful
for testing. `MegaMoE.ranks_per_rack` reports the value in effect.

Inter-rack traffic is aggregated per rack over NIC rails: a rank talks over
InfiniBand only to its rail peers, the ranks of the same lane (rank modulo
`ranks_per_rack`) in the other racks, and each rail peer forwards for its rack
over NVLink. Per forward and remote rack, every rank sends its rail peer there
every token row once, as FP8 activations and E8M0 scales, plus the routes owned
in that rack; the token rows leave at the start of the routed kernel, written
there by the input quantization. The rail peer relays the routes into the routing
slots of the rack's owners as if the source shared the rack, and the owners copy
the token rows from the rail peer over NVLink as soon as they arrive, while the
GEMM already runs on other rows. During FC2, owners add each weighted output row
into the rail peer's per-token partial sum with BF16 bulk reductions over NVLink;
once every owner of the rack has drained its FC2 stores, the rail peer returns
one BF16 row per token, and the source's final combine adds it instead of the
routes owned in that rack. So a token crosses InfiniBand at most once per remote
rack in each direction. The rack partial sums accumulate in BF16, one rounding per
added route, so inter-rack results carry more rounding error than NVLink-only
ones. Inter-rack execution requires MXFP8 activations, and an idle warp after the
dispatch warps (the default kernel configuration has a full idle warpgroup).
Output-store offload is not supported across racks, including implicit offload
enabled by `tile_k >= 256` when the warp layout permits it.

Each rail pair uses `MSCCLPP_MEGAMOE_NET_QPS` queue pairs (default 4, at most 8;
set it identically on every rank): the routes go on the first, the token rows
on the others (or on the first if it is the only one), and the results on all
of them. Token rows and results are pipelined in chunks of up to
`MSCCLPP_MEGAMOE_NET_CHUNK_TOKENS` tokens (default 64; set it identically on
every rank; smaller chunks are used when needed to give every queue pair one):
each chunk is one RDMA write followed by an RDMA atomic on its queue pair's
arrival counter, and the queue pairs take the chunks round robin, each posted by
its own thread. The rail peer lets the owners copy a source's rows chunk by
chunk as they arrive, and the source's final combine waits per token only for
the result chunk holding it. Owners also order their GEMM tiles around the
network: rows of sources in the local rack of the first
`MSCCLPP_MEGAMOE_NET_LOCAL_LEAD` percent of the local experts (default 50) go
first through dispatch and FC1 while network rows arrive, then the network
sources' rows go through FC1 and FC2, so the rail peer returns their rack
partial sums while the remaining local-rack rows run. Experts of at most
`MSCCLPP_MEGAMOE_NET_MAX_MERGED_TILES` tiles (default 3) keep their local-rack
and network rows together when splitting them would add a tile. The
forward stays CUDA Graph capturable. GPU *i* uses IB
device *i*; `MSCCLPP_HCA_DEVICES` remaps devices, which matters when NICs use
Data Direct: a GPU must use the NIC whose Data Direct engine shares its PCIe
switch, or registration falls back to the slower non-Data-Direct path.

The network workspace (`workspace_bytes["network"]`) is registered for
InfiniBand and mapped by the rack's ranks over CUDA IPC. With `R` remote racks it
is about `(1 + R) * max_tokens * (hidden + hidden/32) + 3 * R * max_tokens * hidden * 2`
bytes plus the routing messages and `8 * max_tokens * top_k` bytes per rank
outside the rack. JIT modules built before rail aggregation must be recompiled;
the content-addressed cache does this automatically.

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

Packaged exact-match policies can be loaded with
`mscclpp.megamoe.w4a8.resolve_w4a8_kernel_config`. Resident-grid results can be
loaded with `mscclpp.megamoe.resident_tuning.resolve_resident_tuning`.

JIT profile JSON is grouped by GPU model, for example `"GB300": {"entries": [...],
"provenance": {...}}`. Resolution automatically uses the current CUDA device name
and never falls back to another GPU's profiles. Offline callers can select a
section explicitly with `resolve_w4a8_kernel_config(config, device_name="GB300")`.
Profiles use `"version": 1` with required GPU-model sections.

The packaged GB300 EP32 profiles cover H4096/I6656, 32 local experts per GPU,
1024 global experts, top-8, and 32/64/128/256/512/1024 input tokens per rank
using N128 (`sm_margin=0`). The packaged GB200 EP32 profiles cover H4096/I6656,
4 local experts per GPU, 128 global experts, top-8, and large-batch ragged token
buckets (max_tokens 320, 640, and 1280) using `tile_n=192`, `load_stages=6`,
`dispatch_chunk=4096`, `balanced_token_tiles=True`, `offload_output_store=True`,
and `spread_cluster_scheduling=True`. Select packaged profiles with
`--w4-profile` in the benchmark. Resident-grid tuning metadata is separate from
the selectable JIT policies.

## Benchmark

Launch the routed benchmark with `torchrun` (`--nnodes`, `--node-rank`, and
`--master-addr` for several racks, optionally with `--ranks-per-rack`):

```bash
torchrun --nproc-per-node=4 -m mscclpp_benchmark.megamoe.benchmark \
  --tokens 128 --hidden 4096 --intermediate 6656 --experts 128 --top-k 8 \
  --check
```

Use `--w4-profile` to select an exact packaged or external W4A8 policy, or
override configurable `W4A8KernelConfig` fields (such as
`--load-stages 7 --epilogue-warps 8 --epilogue-registers 208
--transfer-registers 64 --dispatch-chunk 4096 --adaptive-cache-weights`). Use
`--routing-pattern` (`balanced`, `zipf`, `zipf_skewed`, `hot_experts`, or
`lognormal` with `--lognormal-sigma`) to benchmark unbalanced expert routing
distributions. Use `--activation-dtype fp8_static` with optional
`--activation-scale` to run with per-tensor static-scaled FP8 E4M3 activations
and FP8 combine, `--weight-dtype mxfp8 --activation-dtype bf16` to run W8A16,
or `--combine-route-weights` (`MegaMoEConfig(combine_route_weights=True)`) to
apply routing weights during the combine step rather than in FC1/FC2. To export
a per-warp Perfetto flame graph (`.json` or `.json.gz` for `ui.perfetto.dev`),
compile with `NVCC_APPEND_FLAGS=-DMSCCLPP_MEGAMOE_TRACE=1` (with any JIT
policy) and pass `--trace-out trace.json.gz`.
