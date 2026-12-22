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
or non-local entries. Latency RANK_MAJOR, including hierarchical inter-domain dispatch,
can set `emit_local_expert_ids=True` to emit valid IDs in
`[0, num_local_experts)` instead; its default invalid ID is `-1`.
Input routing IDs remain global. Throughput IDs are local to the destination rank, with `-1` marking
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
  `combine_format=DispatchDataType.FP8_E4M3_STATIC` and `scale=(S, C)` (or a
  scalar `scale=S`); MM2 writes `q = E4M3(real * C)` to `combine_input_buffer`,
  and combine computes `FP32(q) * (1 / C)`. Passing a scalar `scale=S` or
  `scale=(S, None)` uses `S` for combine as well. An explicit combine scale must
  be finite and positive with a finite float32 reciprocal, and is accepted only
  for static-FP8 combine. Both scales are selected at dispatch and retained by
  its handle. Combine never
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
* CUDA SM90+ is required; HIP is unsupported. Within one CUDA IPC domain, both
  modes accept 1-64 ranks. Latency `RANK_MAJOR` additionally spans 2-32 equal
  IPC domains via GPUNetIO, with at most 64 ranks per domain and at most 128
  ranks in total (not a claim of hardware qualification of every topology).
  Expert placement is even and contiguous; top-k is 1-16; throughput allows at
  most 128 experts per rank.
* Latency hidden sizes are `256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 4096, 4352, 5120, 5376, 6656, 7168, 8192, 8704, 9216`.
  Throughput combine always consumes BF16 and requires hidden size to be a
  multiple of 8 for 16-byte rows, regardless of the dispatch format. FP8 dispatch
  additionally requires a multiple of 128.
  Default dispatch/combine blocks are `(130, 128)` for latency or `(24, 32)` for
  throughput, clipped to SM count. Custom values must satisfy `D <= 130` and
  `1 <= C <= 128`; latency also requires `D >= R+2`, and latency RANK_MAJOR
  combine requires `C > 1` (`C >= R` across domains). Native shared-memory, residency, and occupancy
  checks still apply. `num_blocks=(D, C)` sets the two grid sizes explicitly. A
  scalar `N` sets the dispatch grid to `N`; latency dispatch reserves two control
  blocks, so combine uses the remaining `N-2` worker blocks, while throughput
  uses `N` for both operations.
* The API does not automatically overlap communication with expert computation
  or provide PyTorch autograd backward support.

## Cross-domain hierarchical latency `RANK_MAJOR`

Ranks form `N = worldSize / domainSize` contiguous, equal IPC domains (2–32
domains, at most 64 ranks per domain and at most 128 ranks in total): rank `r` belongs to
domain `r / domainSize` with local index `r % domainSize`. Inter-domain traffic
flows only between *rail peers*, ranks with the same local index in different
domains, so rank `r` has one RDMA *connection* to rail peer
`d * domainSize + r % domainSize` in each remote domain `d` (`N - 1` connections).
Every connection has its own RDMA send and receive buffers, control packets, and
QPs, so hierarchical buffer memory and QPs per GPU grow linearly with `N - 1`.

Cross-domain EP maps each GPU (`0`–`7`) to `Transport::RDMA0`–`RDMA7` using
`MSCCLPP_HCA_DEVICES` when set, or the default `ibverbs` device order otherwise.
`qps_per_peer` (`qpsPerPeer`, 1–4, default 4) sets the QPs per rail peer
(connection), and `n_tokens_per_chunk` (`nTokensPerChunk`, 1–128, default 8) sets
the tokens per RDMA chunk. Hierarchical dispatch and combine stripe each
connection's chunks round-robin across that connection's QPs.

### Hierarchical dispatch

Latency `RANK_MAJOR` EP automatically uses the hierarchical algorithm when ranks span
2–32 equal, fully IPC-mapped domains (`topk <= 16`; BF16, `FP8_E4M3_STATIC`, or
`MXFP8_E4M3`). Each rank acts as the gateway for its rail peers: a token crosses
a connection once, however many of its routes land in that connection's domain,
and the rail peer forwards it over NVLink. A token routed to several remote
domains is sent once per connection:

- **Control block (block 0).** Counts routes, writes one self-validating `LL8Packet`
  header per connection (`nRemoteTokens` and per-rank counts for the connection's
  domain), publishes local intra-domain counts and completion signals, and posts
  RDMA transfers. Warp `q` drives QP `q` and lane `l` drives connection `l`: QP 0
  sends each connection's header (`Gateway::postPackets`), all QPs post their ready
  chunks (`Gateway::postChunks`), and QP 0 signals each rail peer
  (`Gateway::signalForwardComplete`) once its connection's local forwarding finishes.
- **Forwarder blocks (`1 .. min((gridBlocks - 1) // 2, 16)`).** Each connection's
  forwarder warps read its header (the connection's leader warp also relays the
  per-rank counts to intra-domain peers),
  wait for per-QP `qpSignals`, TMA-load incoming tokens, forward payloads and
  metadata to intra-domain destinations (`Gateway::forward`), and cache routes for
  combine. Forwarder warps are striped across forwarder blocks and dealt
  round-robin to connections, so all connections drain concurrently. Each
  connection's last forwarder warp publishes intra-domain readiness for its rail
  peer as soon as that connection is forwarded (`Gateway::signalIntraDomain`).
- **Producer blocks (remaining worker blocks).** Quantize or TMA-load input
  tokens, enqueue compact remote tokens into each destination connection's RDMA
  send buffer (`Gateway::enqueue`), and store intra-domain tokens directly.
- **Receive.** Each worker block finalizes counts and padding metadata for a
  subset of source ranks, waiting on intra-domain semaphores for intra-domain sources
  and `Gateway::waitIntraDomain` for cross-domain sources.

Dispatch returns without draining QPs. Each rail peer sends a completion signal
(`Gateway::signalForwardComplete`) on its connection's QP 0 after that
connection's forwarders finish, and the next Combine control block consumes every
connection's completion (`Gateway::waitForwardComplete`) before the next Dispatch
reuses the buffers.

### Hierarchical combine

Hierarchical combine uses gateway aggregation for both `RANK_LOCAL_REDUCE` and
`DIRECT_SEND`. For each connection, the gateway reduces its domain's expert outputs
for the rail peer's tokens in FP32 and streams compact partial sums back over RDMA
in per-QP chunks (FP32 by default, or BF16 when `combine_inter_domain_dtype` /
`combineInterDomainDtype` is set to BF16, which rounds each remote-domain partial sum).
Each owner reduces its own intra-domain contributions in FP32, adds the returned
remote-domain partial sums in ascending domain order, and casts to BF16 once
(**FP32 addition grouping differs** from single-domain combine):

- **Control block (block 0).** Exchanges intra-domain start signals, streams each
  connection's ready reduced chunks over RDMA (`Gateway::postChunks`), resets dispatch
  send counters, and waits for every rail peer's Dispatch completion.
- **Worker blocks.** Split into two 16-warp groups. Gateway reductions run first:
  warp groups are striped across worker blocks and dealt round-robin to connections,
  so all connections reduce concurrently. Domain `d` rotates the assignment so group
  slot `s` serves the connection to domain `(d + 1 + s) % N` (`Gateway::reduce`: each
  connection's chunk 0 launches uncontested, and later chunks are paced so that each
  connection keeps about its share of one grid wave of TMA loads in flight). Groups
  then reduce local tokens and fuse every connection's remote partial sums directly
  as chunks arrive (`Gateway::poll`/`wait`).

Combine requires at least `worldSize` blocks and **exactly one fresh Dispatch
before every Combine**, including CUDA graph replays.

### Cross-round synchronization

Each connection runs the same protocol independently. Rail peers (`A`, `B`) and `B`'s
intra-domain peers (`B'`) alternate
`Dispatch -> Combine` rounds on their bound CUDA streams using a monotonic
per-round `flag` (shown below for `A -> B -> B'` dispatch and `B' -> B -> A`
combine; the reverse direction is symmetric):

```mermaid
sequenceDiagram
    participant A as Rank A (Domain 0)
    participant B as Gateway Rank B (Domain 1)
    participant B2 as Peer Rank B' (Domain 1)

    loop Each round (monotonic flag)
        Note over A,B2: Dispatch
        Note over A: Reset local combine QP counters
        A->>B: RDMA header (token counts, round flag)
        A->>B: RDMA token chunks + increment dispatch QP counters
        B->>B2: Write token count (round flag) + TMA-store tokens
        Note over B: Last forwarder resets dispatch QP counters
        B->>B2: Signal intra-domain payload ready (round flag)
        B->>A: RDMA forward-complete signal

        Note over A,B2: Stream boundary (expert compute)

        Note over A,B2: Combine
        B->>B2: Intra-domain ready signal
        B2->>B: Intra-domain ready signal
        B2-->>B: TMA-load expert outputs and reduce domain partials
        B->>A: RDMA reduced chunks + increment combine QP counters
        Note over B: Wait and reset forward-complete signal
        Note over A: Wait for reduced chunks, wait and reset forward-complete signal
    end
```

During `Dispatch`, `A` resets its combine QP counters before sending the
round-tagged header and token chunks to `B`. Once `B`'s forwarder warps for the
connection to `A` finish relaying `A`'s tokens to intra-domain peers (`B'`), the
connection's last forwarder warp resets that connection's dispatch QP counters
before `B` notifies `B'` (intra-domain ready) and `A` (RDMA forward-complete).
During `Combine`,
intra-domain peers synchronize before `B` gathers and reduces domain partials back
to `A`, while each rank waits on and resets every rail peer's forward-complete signal
before the stream can enter the
next `Dispatch`—ensuring receive buffers and counters are never reused while
prior-round transfers are in flight or before local resets complete.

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

The MSCCL++ backend requires SM90+. Hierarchical latency `rank_major` also supports
2-32 equal NVLink/IPC domains (at most 128 ranks) connected by GPUNetIO. Set `MSCCLPP_HCA_DEVICES`
to the GPU-index-ordered HCA list for the hosts; NCCL-EP uses its own
`NCCL_IB_HCA`/GIN configuration. The benchmark records the discovered IPC domain
size for MSCCL++ and the LSA-team count and GIN type for NCCL-EP in metadata.
It does not emulate topology or override the NIC mapping automatically.

For example, on 32 ranks split into two physical NVL16 domains, benchmark BF16
rank-local aggregation with 16 experts per rank:

```bash
mpirun -np 32 -x MASTER_ADDR=<head-node-ip> -x MASTER_PORT=29500 \
    python -m mscclpp_benchmark.moe_bench \
    --backend unfused --comm mscclpp-ep --comm-mode latency --layout rank_major \
    --combine-mode rank_local_reduce --compute none \
    --dispatch-dtype bf16 --combine-dtype bf16 \
    --tokens 64 --hidden 4096 --top-k 8 --num-experts 512 \
    --qps-per-peer 4 --n-tokens-per-chunk 16 \
    --graph layer --graph-batch 50 --check
```

Run the same command with `--comm nccl-ep` (without `--n-tokens-per-chunk`) for
NCCL-EP. `--qps-per-peer` also sets NCCL-EP's QPs per rank; `--n-tokens-per-chunk`
and `--combine-inter-domain-dtype` are MSCCL++-specific. Omitting these options
preserves each backend's defaults. MSCCL++ hierarchical `--n-tokens-per-chunk`
accepts any integer from 1 through 128, including non-powers-of-two; all ranks
must use the same chunk setting.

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
- `--qps-per-peer`: optional QPs per remote peer (`1`–`4` for `mscclpp-ep`
  hierarchical, or positive integer `num_qp_per_rank` for `nccl-ep`).
- `--n-tokens-per-chunk`: optional `1`–`128` tokens per RDMA chunk for
  `mscclpp-ep` hierarchical latency.
- `--combine-inter-domain-dtype`: `fp32` (default) or `bf16` inter-domain
  partial-sum wire format for `mscclpp-ep` hierarchical latency `rank_major` combine.
- `--dispatch-dtype`: `bf16` (default), `fp8_e4m3`, `fp8_e4m3_static`, or
  `mxfp8_e4m3`. MSCCL++ accepts `mxfp8_e4m3` for latency `rank_major` and for
  throughput `token_major`/`rank_major`; throughput inputs are prequantized
  outside the timed loop. Paired with `--fp8-scale`, `--fp8-input-mode`
  (`quantize`/`prequantized`), and `--combine-dtype` (`bf16`/`fp8_e4m3_static`).
  NCCL-EP supports `bf16` and `fp8_e4m3` in latency `expert_major` or `rank_major`
  (NCCL-EP rank-major FP8 uses block scales and BF16 combine, whereas MSCCL++
  rank-major maps `fp8_e4m3` to static scaling).
- `--graph layer --graph-batch N`: captures `N` dispatch+combine pairs in one
  CUDA graph (MSCCL++ latency/throughput, NCCL-EP latency, and DeepEP with
  `EP_DISABLE_GIN=1`; `deepep` rejects `--graph layer` when `EP_DISABLE_GIN=0`).
  `--check` validates combine output before and after timing.

See `python/mscclpp_benchmark/moe_bench/README.md` for full CLI options,
routing presets, end-to-end MoE layer benchmarking (FlashInfer MXFP8/MXFP4
grouped GEMM), and JSON reporting.
