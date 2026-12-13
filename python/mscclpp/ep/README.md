# Expert-parallel PyTorch interface

`mscclpp.ep` is an optional PyTorch tensor interface backed by the native
`mscclpp.mscclpp_ep_cpp` runtime. Install `mscclpp[ep,cuda12]` or
`mscclpp[ep,cuda13]` for the appropriate CUDA version. Source builds must
use CUDA and enable the Python and EP targets
(`MSCCLPP_USE_CUDA=ON`, `MSCCLPP_BUILD_PYTHON_BINDINGS=ON`, and
`MSCCLPP_BUILD_EXT_EP=ON`). Importing the root `mscclpp` package does not
eagerly import this interface.

## Minimal latency example

Save this as `ep_identity.py` and run `mpirun -np 8 python ep_identity.py` on one
host with eight CUDA GPUs visible to each process. `mpi4py` is needed for this
example; `CommGroup(torch_group=...)` also accepts an initialized PyTorch
distributed process group.

```python
from mpi4py import MPI
import torch

from mscclpp import CommGroup
from mscclpp.ep import MoECommunicator, MoECommunicatorConfig, MoEMode


def main():
    world = MPI.COMM_WORLD
    local = world.Split_type(MPI.COMM_TYPE_SHARED)
    torch.cuda.set_device(local.Get_rank())
    device = torch.device("cuda", local.Get_rank())
    group = CommGroup(mpi_comm=world)

    config = MoECommunicatorConfig(
        comm=group,
        device=device,
        mode=MoEMode.LATENCY,  # EXPERT_MAJOR by default
        num_experts=world.Get_size(),  # one expert per rank
        hidden_size=4096,
        topk=1,
        max_tokens_per_rank=64,
    )
    moe = MoECommunicator(config)
    if not moe.is_available():
        raise RuntimeError("EP is unavailable for this configuration")
    moe.initialize()  # collective; all ranks must call in the same order
    stream = torch.cuda.current_stream(device)

    with torch.cuda.stream(stream):
        x = torch.randn((32, 4096), dtype=torch.bfloat16, device=device)
        ids = torch.full(
            (32, 1),
            (world.Get_rank() + 1) % world.Get_size(),
            dtype=torch.int64,
            device=device,
        )
        weights = torch.ones((32, 1), dtype=torch.float32, device=device)
        received, handle = moe.dispatch(x, ids, weights, stream=stream)

        # Identity expert, topk=1, weight=1. The tensor is capacity-sized;
        # native combine ignores rows outside its private routing metadata.
        result = moe.combine(received.tokens, handle, stream=stream)

    # Caller-owned completion, only for checking the example and safe teardown.
    stream.synchronize()
    group.barrier()  # peers also finish before registered buffers are released
    torch.testing.assert_close(result, x, rtol=0, atol=0)


if __name__ == "__main__":
    main()
```

Keep communicators, runtimes, handles, and results function-local so they are
released after GPU completion and the peer barrier, **before Python interpreter
shutdown**. Do not rely on module-global destruction order for communication
resources. The wrapper itself does not synchronize on destruction.

All ranks must configure matching dimensions, layout, capacity, and algorithms,
and invoke collectives in the same order. Initialization is idempotent and is
otherwise performed lazily by `prepare`, `dispatch`, or
`get_dispatch_output_buffer`.
`is_available()` reports basic native availability for the resolved topology
and capacity; check it consistently across ranks before explicit initialization.
Per-launch validation still applies.
For supported CUDA graph capture, construction and initialization are caller
preconditions; the Python wrapper does not query capture state. An explicit
`device` is honored during native construction and initialization, even when
another CUDA device is current; the previous device is restored afterward.
Operations use the caller stream's device scope.

`MoECommunicator` takes a frozen `MoECommunicatorConfig`. To change settings,
create a new config with `dataclasses.replace(config, ...)`.

## Shapes, counts, and computation

Let `R` be the rank count, `A` the active per-rank capacity, `H` the hidden size,
`K` the top-k count, and `L = num_experts / R`. `A` defaults to the configured
`max_tokens_per_rank`. A call's `runtime_max_tokens_per_rank=A` may reduce it,
provided `num_input_tokens <= A <= configured_capacity` and all ranks agree.
Runtime-owned payload and communication storage is allocated at configured
capacity; returned runtime views and strides use **active** capacity. Calls do
not resize those buffers or read counts back to the host.

| Mode / layout | `tokens` shape | Count metadata | Physical row grouping | Expert-output contract |
| --- | --- | --- | --- | --- |
| LATENCY / EXPERT_MAJOR (default) | `[L, R*A, H]` | `layout.num_tokens_per_expert` | One fixed slice per local expert | BF16 per-expert results; native combine applies the original routing weights |
| LATENCY / RANK_MAJOR | `[R, A, H]` | `layout.num_tokens_per_rank` | One fixed slice per source rank | BF16 by default, or explicitly configured static-scale FP8 weighted local sums; unweighted per-topk rows for DIRECT_SEND |
| THROUGHPUT / TOKEN_MAJOR (default) | `[R*A, H]` | Optional `layout.num_tokens_per_expert` (prepare `output_count[L]`) | Compact source-rank segments, preserving token order | BF16 already-weighted local expert sums |
| THROUGHPUT / RANK_MAJOR | `[R, A, H]` | Optional `layout.num_tokens_per_rank` (prepare `output_count[R]`) | One fixed slice per source rank | BF16 already-weighted local expert sums |

Counts, when present, are CUDA int32 tensors. Latency dispatch always returns
them through `DispatchLayoutInfo`. Throughput counts are written only to the
caller-provided `output_count` tensor passed to explicit preparation. Both
the preparation handle and dispatch metadata retain that tensor: dispatches
using the handle expose it as `layout.num_tokens_per_expert` for TOKEN_MAJOR or
`layout.num_tokens_per_rank` for RANK_MAJOR, without copying. The other field is
`None`. Count-free preparation and automatic dispatch leave both fields as
`None`. Reusing a preparation handle reuses the counts without rewriting them.

In TOKEN_MAJOR, preparation's per-expert `output_count` is an expert workload
statistic, not a description of physical row ranges. One token row can route
to multiple local experts, so it increments multiple expert counts while
occupying only one physical row. Consequently, expert counts cannot determine
the number of valid rows or their offsets.

TOKEN_MAJOR rows are grouped by source rank and then by source token order.
Describing those segments would require `num_tokens_per_rank`; their offsets
would be `exclusive_cumsum(num_tokens_per_rank)`. That metadata is not currently
exposed. The output remains capacity-sized, and native combine uses private
routing metadata to ignore unused tail rows. When RANK_MAJOR `output_count` is
requested, a GPU mask can be formed with
`torch.arange(A, device=device)[None, :] < output_count[:, None]`. Capacity
tails and padded metadata are unspecified.

Input `topk_ids` is contiguous CUDA int64 `[num_input_tokens, K]`, using global
expert IDs in `[0, num_experts)` or negative values for dropped routes.
`weights`, when provided, is contiguous CUDA FP32 of the same shape; omission
means one per valid route. Routing values are not read or validated on the host.

RANK_MAJOR and throughput outputs include CUDA int32 `topk_ids` and FP32
`weights` with shape `tokens.shape[:-1] + (K,)`. Latency IDs are global by
default, with `invalid_token_expert_id` (default `num_experts`) marking dropped
or non-local entries. Latency RANK_MAJOR can set `emit_local_expert_ids=True`
to emit valid IDs in `[0, num_local_experts)` instead; its default invalid ID is
`-1`. Throughput IDs are local to the destination rank, with `-1` marking
invalid routes in valid rows.

Latency RANK_MAJOR must dispatch into the runtime-owned buffer. It also exposes
the required `combine_input_buffer`. Its dtype is BF16 by default and can be
configured as E4M3 with `FP8_E4M3_STATIC` dispatch.
With `CombineMode.DIRECT_SEND`, that buffer and expert outputs have shape
`[R, A, K, H]`: write unweighted per-topk results for entries whose returned
`topk_ids` identify a local expert. Combine applies the original routing weights
during FP32 reduction. Otherwise write already-weighted, locally reduced rank
partials with shape `[R, A, H]`; combine sums one partial per distinct
destination rank without applying weights again. Before `combine`, place these
results in the runtime-owned buffer, either by computing there or by explicitly
copying them there. Latency rank-major combine rejects an external expert-output
tensor rather than performing a hidden staging copy. Both throughput layouts
have the same exact-buffer requirement: pass `combine_input_buffer`, after
writing or copying BF16 expert results into it. Throughput dispatch payload,
top-k IDs, weights, and FP8 scales are also runtime-owned views.

`combine` returns token outputs only and has no `output_topk_weights` argument.

THROUGHPUT supports only `CombineMode.RANK_LOCAL_REDUCE`.
For preweighted expert outputs, use `combine(..., apply_router_weights=False)`
with latency `DIRECT_SEND` (either layout). The default is `True` for
`DIRECT_SEND`, `False` otherwise. Other modes ignore this option.

## Formats and buffers

* BF16 dispatch uses BF16 inputs/outputs and no block scales.
* Latency EXPERT_MAJOR FP8 uses one FP32 scale per 128 hidden elements and
  quantizes **BF16 input** on the fly with
  `QuantConfig(format=DispatchDataType.FP8_E4M3)` and does not accept
  precomputed input scales. Returned FP32 scales have logical shape
  `[L, R*A, H//128]`, transposed from physical `[L, H//128, R*A]`; they are not
  contiguous in logical order.
* Latency RANK_MAJOR static FP8 uses a finite positive scalar `S` and has two
  explicit input modes. The default accepts contiguous `torch.float8_e4m3fn`
  input with
  `QuantConfig(format=DispatchDataType.FP8_E4M3_STATIC, scale=S)` and transports it
  byte-for-byte. To fuse quantization into dispatch, pass BF16 input with
  `QuantConfig(format=DispatchDataType.FP8_E4M3_STATIC, scale=S,
  input_mode=QuantConfig.InputMode.QUANTIZE)`. The fused path computes
  `q = E4M3(real * S)` once per token before sending the same FP8 row to each
  destination. Neither mode has a block-scale sideband.
* Latency RANK_MAJOR combine input is BF16 by default. This means MM2 has
  already produced/dequantized BF16 output. Static-FP8 dispatch may instead set
  `combine_format=DispatchDataType.FP8_E4M3_STATIC`; MM2 writes
  `q = E4M3(real * S)` to `combine_input_buffer`, and combine computes
  `FP32(q) * (1 / S)` with the existing dispatch scale. Combine never
  quantizes; it applies FP32 route weights only for `DIRECT_SEND`, accumulates
  in FP32, and writes BF16.
* Throughput FP8 requires `torch.float8_e4m3fn` input and
  `QuantConfig(format=DispatchDataType.FP8_E4M3, block_scales=scales)`, where
  `scales` is contiguous CUDA FP32 `[num_input_tokens, H//128]`. Output scales
  have shape `tokens.shape[:-1] + (H//128,)` and are contiguous.
* Latency RANK_MAJOR additionally supports
  `QuantConfig(format=DispatchDataType.MXFP8_E4M3)`. It takes BF16 input,
  returns E4M3 payload plus contiguous uint8 E8M0 scales with shape
  `[R, A, H//32]`, and requires `H` to be divisible by 32.
* Throughput TOKEN_MAJOR and RANK_MAJOR support prequantized
  `torch.float8_e4m3fn` input with
  `QuantConfig(format=DispatchDataType.MXFP8_E4M3, block_scales=scales)`.
  `scales` is contiguous CUDA uint8 `[num_input_tokens, H//32]`; each byte `s`
  represents `2**(s - 127)` (255 denotes NaN). Payload and scales are transported
  unchanged. Output scales have shape `tokens.shape[:-1] + (H//32,)` and are
  contiguous, including hidden sizes divisible by 32 but not 128.
* Combine always returns BF16. E4M3 expert input is supported only for latency
  RANK_MAJOR static-FP8 dispatch and must be explicitly configured. MXFP8
  dispatch and every other combine consume BF16 expert output.

**Standalone MXFP8 reference conversions**

The benchmark package provides reusable PyTorch reference conversions without
importing MPI or the native MSCCL++ extensions:

```python
from mscclpp_benchmark.moe_bench.quantization import quantize_mxfp8, dequantize_mxfp8

payload, scales = quantize_mxfp8(x)
restored_fp32 = dequantize_mxfp8(payload, scales)
```

These helpers run on CPU or CUDA, accept noncontiguous tensors, preserve leading
dimensions, and use one unswizzled E8M0 scale per 32 elements. Quantization
accepts finite BF16, FP16, or FP32 inputs and produces contiguous buffers suitable
for prequantized throughput dispatch after moving them to CUDA. Zero blocks use
scale byte 127; nonzero scales match the native EP clamp to bytes 1 through 254.
Dequantization also handles externally supplied scale byte 0 (`2**-127`) and
byte 255 (NaN). Quantization can underflow tiny values; reconstruction can
overflow the FP32 range. These helpers are numerical references, not native
Blackwell GEMMs or communication tests.

Call quantization before the timed loop. Its finite-input check synchronizes
CUDA inputs and is not CUDA-graph-capture safe. With PyTorch and pytest installed,
the focused tests run directly from a source checkout, including a Colab runtime,
without building MSCCL++ or installing MPI:

```bash
PYTHONPATH=python python -m pytest --noconftest python/test/test_ep_quantization.py
```

CPU tests run everywhere; CUDA cases run only when a GPU is available. Reference
FP8 conversion does not imply the GPU supports native FP8 arithmetic or MXFP8
GEMMs. Multi-rank dispatch/combine and hardware performance require separate
validation.

Configure a default `quant` on the communicator or override it per dispatch.
Explicit `QuantConfig(format=DispatchDataType.BF16)` overrides an FP8 default.
There are no implicit casts or contiguous copies to accept incompatible input;
static FP8 performs BF16 conversion only when its explicit fused mode is selected.
Payload pointers must be 16-byte aligned. `output_buffer` must match the active
dispatch shape, while `combine(out=...)` must be `[num_input_tokens, H]`; both
require the exact dtype, device, and contiguous layout. Only latency
EXPERT_MAJOR permits an external dispatch `output_buffer`. Other layouts require
the exact runtime-owned dispatch buffer.
`get_dispatch_output_buffer(quant=..., runtime_max_tokens_per_rank=...)` returns
a correctly shaped runtime view without moving data.

**Buffer aliasing is the caller's responsibility and is not checked.**
Dispatch payload, routing, and scale inputs must not overlap its output or
runtime receive storage written by the operation. Combine outputs must be
disjoint from expert inputs and runtime combine storage. Latency RANK_MAJOR and
both throughput layouts require the exact runtime `combine_input_buffer`.
These restrictions apply on a single stream too: arbitrary in-place operations
and partially overlapping copies are unsupported.

Throughput's runtime dispatch and BF16 combine views use **separate storage**.
Expert computation can read BF16 or FP8 dispatch data while writing BF16 results
into `combine_input_buffer` without overwriting the dispatched payload.
Runtime views are reused by later operations, not independent results.

## Streams, handles, and limitations

* Each operation runs on the supplied stream (`None` means the device's current
  PyTorch stream). Expert computation and combine must use the stream of their
  dispatch; combine raises `ValueError` on a different stream. A dispatch that
  reuses a `PrepareHandle` must use the preparation stream. Later operations may
  use another stream only if the caller orders them after all earlier work on
  the communicator, including CUDA graph replays, which the wrapper cannot see.
  The wrapper creates no internal CUDA stream or event, inserts no cross-stream
  dependencies, and performs no host count readback. Host calls sharing a
  communicator must be serialized.
* `prepare` is throughput-only. Pass an `output_count` CUDA int32 tensor only
  when per-expert or per-rank counts are needed. Omit `prepare_handle` for
  count-free automatic GPU preparation, or reuse a `PrepareHandle` for unchanged
  IDs, pointer, token count, and active capacity. All ranks must choose the same
  path. A new preparation, including automatic preparation, invalidates earlier
  preparation and dispatch handles. Complete the matching combine before the
  next dispatch or preparation because runtime storage is reused. A dispatch
  that explicitly reuses a preparation leaves that `PrepareHandle` reusable.
  The Python wrapper checks handle type and runtime ownership, while the native
  runtime validates handle freshness and exact preparation pointer, token count,
  capacity, and block count. Preparation mismatches raise an MSCCL++ error
  rather than a Python `ValueError`.
* Keep routing and borrowed metadata unchanged through matching combine work.
  Python handles retain the native runtime and borrowed tensors; tensor storage
  retains native owners even across slices and views, without owner cycles.
  PyTorch allocations are recorded on the caller stream to prevent premature
  allocator reuse. This is not cross-stream execution or peer synchronization.
  The caller must complete **all local and peer GPU use** before releasing the
  last runtime, handle, or view.
* CUDA graph replay supports throughput dispatch/combine with either preparation
  captured in the graph (automatically by dispatch or explicitly before dispatch)
  or a reusable `PrepareHandle` created before capture. Construct, initialize,
  and warm up outside capture; for the reusable-handle path, also prepare outside
  capture and keep routing unchanged.
  Captured preparation recomputes routing on each replay, so routing values may
  change while their buffer pointer, shape, and active capacity remain fixed.
  Preserve graph ordering, buffers, and owners through the last replay. Python
  handle checks run during capture, not replay.
* Latency EXPERT_MAJOR and RANK_MAJOR dispatch/expert-write/combine can also be
  captured and replayed with one or more complete dispatch/combine iterations
  per graph. Construct, initialize, and warm up the runtime outside capture;
  input, routing, and weight values may change while their pointers, shapes,
  token count, and active capacity remain fixed. Every rank must replay
  collectives in the same order.
* CUDA SM90+ and one IPC domain are required; HIP and inter-domain transports
  are unsupported. The implementation accepts 1-64 ranks, not a claim of
  hardware qualification of every 64-rank topology. Expert placement is even
  and contiguous; top-k is 1-16; throughput allows at most 128 experts per rank.
* Latency hidden sizes are `256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 4096, 4352, 5120, 5376, 6656, 7168, 8192, 8704, 9216`.
  Throughput combine always consumes BF16 and requires hidden size to be a
  multiple of 8 for 16-byte rows, regardless of the dispatch format. FP8 dispatch
  additionally requires a multiple of 128.
  Default dispatch/combine blocks are `(130, 128)` for latency or `(24, 32)` for
  throughput, clipped to SM count. Custom values must satisfy `D <= 130` and
  `1 <= C <= 128`; latency also requires `D >= R+2`, and latency RANK_MAJOR
  combine requires `C > 1`. Native shared-memory, residency, and occupancy
  checks still apply. `num_blocks=(D, C)` sets the two grid sizes explicitly. A
  scalar `N` sets the dispatch grid to `N`; latency dispatch reserves two control
  blocks, so combine uses the remaining `N-2` worker blocks, while throughput
  uses `N` for both operations.
* The API does not automatically overlap communication with expert computation
  or provide PyTorch autograd backward support.

## Unified EP benchmark

`python -m mscclpp_benchmark.moe_bench` compares MSCCL++ EP (`--comm mscclpp-ep`),
NVIDIA NCCL-EP (`--comm nccl-ep`), and DeepEP V2.5 (`--comm deepep`, `EPBuffer`)
using the same BF16 tokens, routing IDs, and weights. Pass `--compute none` for
comm-only dispatch+combine benchmarking and `--profile-kernels` (with optional
`--flush-l2`) for per-kernel Kineto CUDA timings. Install PyTorch plus the
communication backends being compared: this project's EP extension, NCCL's
`nccl4py` package exposing `nccl.core` and `nccl.ep`, or DeepEP V2.5 exposing
`deep_ep.EPBuffer`. NCCL-EP also needs compatible `libnccl_ep.so`/`libnccl.so`
libraries and its JIT kernel build environment (if necessary, add
`-I<nccl-build>/include` through `NVCC_PREPEND_FLAGS` and use a fresh
`NCCL_EP_JIT_CACHE_DIR` after fixing JIT errors).

Launch with `torchrun`, `mpirun`, or `srun` (one process per GPU):

```bash
# Latency rank_major comm-only comparison (repeat with --comm nccl-ep or --comm deepep)
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
    --backend unfused --comm mscclpp-ep --comm-mode latency --layout rank_major \
    --compute none --tokens 128 --hidden 7168 --num-experts 256 --top-k 8 \
    --graph-batch 1 --profile-kernels --flush-l2

# Latency expert_major FP8 dispatch (also supported with --comm nccl-ep or --comm deepep)
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
    --backend unfused --comm mscclpp-ep --comm-mode latency --layout expert_major \
    --compute none --dispatch-dtype fp8_e4m3 \
    --tokens 128 --hidden 7168 --num-experts 256 --top-k 8 --profile-kernels

# Throughput rank_major with CUDA graph replay and combine correctness check
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
    --backend unfused --comm mscclpp-ep --comm-mode throughput --layout rank_major \
    --compute none --tokens 128 --hidden 7168 --num-experts 256 --top-k 8 \
    --graph layer --graph-batch 50 --check --profile-kernels
```

For multi-node `mpirun` or `srun` launches, set `MASTER_ADDR` to rank 0's IP or
hostname reachable by every rank (`MASTER_PORT` defaults to `29500`).

The MSCCL++ backend still requires SM90+ and one IPC domain; the benchmark does
not add inter-domain transport support.

Key EP knobs in `moe_bench`:
- `--comm-mode`: `latency` or `throughput` (ignored by `deepep`, which always uses `EPBuffer`).
- `--layout`: `expert_major` or `rank_major` for latency; `token_major` or
  `rank_major` for MSCCL++ throughput; `token_major` (`Layout.FLAT`) or
  `expert_major` for NCCL-EP throughput; `rank_major` (default) or `expert_major`
  for DeepEP.
- `--comm-blocks`: optional `N` or `D,C` block grid for `mscclpp-ep`, or scalar
  `N` (`num_sms`) for `deepep`.
- `--combine-mode`: `rank_local_reduce` or `direct_send` (for `mscclpp-ep`
  latency `expert_major` and `deepep` `allow_multiple_reduction=1` vs `0`).
- `--dispatch-dtype`: `bf16` (default), `fp8_e4m3`, `fp8_e4m3_static`, or
  `mxfp8_e4m3`. MSCCL++ accepts `mxfp8_e4m3` for latency `rank_major` and for
  throughput `token_major`/`rank_major`; throughput inputs are prequantized
  outside the timed loop. Paired with `--fp8-scale`, `--fp8-input-mode`
  (`quantize`/`prequantized`), and `--combine-dtype` (`bf16`/`fp8_e4m3_static`).
- `--graph layer --graph-batch N`: captures `N` dispatch+combine pairs in one
  CUDA graph (MSCCL++ latency/throughput, NCCL-EP latency, and DeepEP with
  `EP_DISABLE_GIN=1`; `deepep` rejects `--graph layer` when `EP_DISABLE_GIN=0`).
  `--check` validates combine output before and after timing.

See `python/mscclpp_benchmark/moe_bench/README.md` for full CLI options,
routing presets, end-to-end MoE layer benchmarking (FlashInfer MXFP8/MXFP4
grouped GEMM), and JSON reporting.
