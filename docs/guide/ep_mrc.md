# Opt-in MRC for cross-domain EP

Build with `MSCCLPP_GPUNETIO_SDK=ON` and a matching
`MSCCLPP_DOCA_SDK_ROOT`. The default embedded OSS provider and all existing
host/IPC paths remain separate. On every rank, set `MSCCLPP_EP_MRC=1` before
collective runtime initialization. Unset it (or use `0`) for existing behavior.
An OSS build rejects this opt-in rather than falling back.

The cross-domain scope is CUDA SM90+, two equally sized IPC domains of at most
64 distinct GPUs each, LATENCY, RANK_MAJOR, BF16 dispatch/combine,
`qpsPerPeer` from 1 to 4, capacity at most 4096, and the existing
supported hidden widths. Both DIRECT_SEND and RANK_LOCAL_REDUCE retain their
existing weighting contracts. The latter consumes caller-prepared BF16
rank-local expert sums. Remote-domain partials retain the configured FLOAT32
or BFLOAT16 wire rounding; the final output is BF16.

An IPC domain may span physical hosts in one NVLink fabric. Physical GPU UUIDs
must be unique and each physical host must belong entirely to one domain.
The existing native IPC path is retained when all ranks form one domain;
setting the MRC opt-in does not force RDMA traffic in that case.

Use the same fixed capacity on all requests, default block counts (`0`, or
the resolved default values used by Python),
strict dispatch/combine pairs, and one CUDA stream for the runtime's lifetime.
FP8/MXFP8, graphs, concurrent streams, arbitrary compute overlap, more than
four QPs, and other topologies are not supported by this
opt-in. Existing non-MRC format and graph support is unchanged. Python uses
the same runtime and environment switch and communicator configuration.
No new Python channel or provider exists.

## Receive visibility

`MSCCLPP_EP_MRC_RECEIVE_VISIBILITY` is unset or `explicit` by default.
Set it to exactly `implicit` on **every** rank to request the existing
`ReceiveVisibility::Implicit` packet-transport policy. Values are case-sensitive;
empty/unknown values, rank disagreement, or Implicit without cross-domain MRC
are rejected collectively before endpoint creation. There is no automatic
mode selection or fallback. Ownership remains GPUNetIO **Exclusive** in both cases.
The benchmark prints the selected policy, control geometry and worker limit.
Worker grids are determined at runtime as described below, not hardcoded to one CTA.

Explicit establishes receive DMA visibility with DUMP before publishing each
completion. Implicit relies on hardware/allocation-qualified payload visibility
at the receive CQE: selecting it asserts that guarantee for the deployed
GPU/NIC/Data Direct memory path. It is not a GPU fence, an automatic platform
capability check, or general qualification of other hardware. The existing
SDK path requires mlx5 Data Direct memory, SM90+, and GPU-owned exported RC QPs;
it already carries this policy through the endpoint and channel APIs.
General-command metadata (including first-use target binding) still uses DUMP
in **both** policies. Compact updates and notifications skip DUMP only when
Implicit was requested. Receiver-local control updates retain system-release
ordering, and consumers retain system-acquire loads.

Qualify payload correctness, repeated reuse, and unsuppressed memcheck on the
exact topology/provider/allocation before accepting Implicit results. Passing
host parser/model tests does not establish a DMA visibility guarantee.

## Explicit logical-domain simulation

For an explicitly labeled simulated cross-domain experiment, set
`MSCCLPP_IPC_DOMAIN_SIZE` consistently on **all** ranks before constructing the
bootstrap. This optional positive integer must divide the discovered physical
IPC-domain size. It only subdivides contiguous ranks within a real domain;
it cannot merge different fabrics or override physical-domain validation.
Unset it to retain automatic physical discovery.

For example, eight four-GPU hosts in one physical fabric give 32 ranks.
With hosts contiguous in rank order, `MSCCLPP_IPC_DOMAIN_SIZE=16` creates two
logical domains of four hosts each. `MSCCLPP_EP_MRC=1` then forces the paired
gateway path between them. This is **simulated cross-domain**, not evidence
of a physical cross-rack configuration. Do not subdivide a physical host.

## Routing and progress

This path preserves the branch's native hierarchical architecture, not an
all-remote-peer mesh. Rank `r` connects only to its counterpart
`(r + ranks_per_domain) % nranks`. Dispatch sends one compact token per
remote-domain destination set, and the counterpart forwards it over local
IPC to the selected expert ranks. Combine gathers local expert contributions,
sends a domain partial back over the paired gateway, and adds the source's
local-domain partial. Expert arithmetic remains floating-point GPU reduction;
MRC accumulation is used only for 64-bit integer completion control.

The opt-in executes five stream-ordered stages per dispatch/combine, reusing
the native packing, forwarding, metadata and reduction routines. Control,
metadata and closing synchronization remain single-CTA. Packing, forwarding
and both combine reductions now stripe tokens across multiple data CTAs using
the fused path's block-first/group-second ownership. Only thread zero in exchange
and closing synchronization stages owns/posts/progresses the SDK QP. Producers
finish before posting; forwarding/reduction follows receive completion.
These stage boundaries remain intact; packing/forwarding/reduction is not
overlapped with network writes.

This intentionally changes the opt-in MRC **data-worker default** from one CTA
to an automatically bounded grid. Existing default request block counts remain
the worker budget; native/non-MRC paths and public request ABI are unchanged.
For each data stage the grid is capped by that budget, kernel residency, the
SM count (at most one CTA per SM), and `ceil(token_bound/groups_per_CTA)`, with
at least one CTA. Local pack/reduce use the request's actual token count.
Remote forward/reduce use the fixed capacity, since the incoming compact count
is GPU-resident and may differ from the local count. Groups use existing
width-dependent producer/forwarder tuning; combine uses two groups per CTA.

Set `MSCCLPP_EP_MRC_WORKER_BLOCKS=1` on all ranks to retain single-CTA data work
for comparison/fallback, or an integer in `[1,128]` to cap the automatic grid.
Unset means automatic; empty, zero, signed, whitespace, out-of-range values, or
rank disagreement are rejected collectively during runtime initialization. This
limit never enlarges a budget or changes control/exchange/finish geometry.
Existing MRC default-only request block-count restrictions remain; no new API
parameter is required.

Additional opt-in environment controls (all validated collectively during
`initialize()`, requiring rank agreement):
- `MSCCLPP_EP_MRC_EXCHANGE_MODE`: `windowed` (default), `direct`, or `direct-fused`.
- `MSCCLPP_EP_MRC_LL16_THRESHOLD`: integer in `[0, 65536]` bytes (`0` disables the
  LL16 tiny-frame ring; default `24576`).
- `MSCCLPP_EP_MRC_COMBINE_WAVE_SPLITS`: `0`, `1` (default), or `2` to control
  combine wave splitting in direct-fused streaming mode.

Each forward CTA participates in the last-worker completion even if idle.
Forward TMA stores are drained, every participating lane system-fences IPC
metadata, and the final AcqRel arrival resets receive counters once and
system-release-publishes readiness. The next combine control stage resets the
forwarder count; the stream boundary prevents reset racing an earlier epoch.
Producer slot/compact-token allocation remains atomic. Group-private TMA
barriers and shared tiles never cross CTAs, and stores finish before tile reuse.
Multi-CTA staged remote reduction disables fused-path chunk-load wave pacing:
it has no concurrent network/local reduction to prioritize and needs no
inter-CTA spin dependencies. One-CTA fallback retains the old pacing.
All send data is complete at the following stream-ordered exchange, and
combine finish still protects peer expert inputs and network landing buffers.

Each exchange includes a peer-consumption barrier and transfers fixed-capacity
storage in chunks of at most 256 KiB, even for empty/asymmetric traffic. A
monotonic, never-reset **per-QP** counter records true +1 chunk completions.
`MSCCLPP_EP_MRC_WINDOW_DEPTH` defaults to `1`, retaining the qualified
one-chunk-per-QP fallback. Opt in collectively to an integer `2` through `8`
to post that many chunks per QP per window (at most 32 chunks/8 MiB per
direction). Other values, rank disagreement, or depth>1 without two-domain
MRC are rejected before endpoint creation. This is experimental and needs
fresh correctness, memcheck and timing qualification on the actual hardware.
One exclusive owner posts each window round-robin and progresses every QP
between posting rounds at depth>1. The final window may use fewer QPs or
different chunk counts on individual QPs.
All active QPs are progressed round-robin, including deferred application ACKs,
until each QP's own receive target (previous completed count plus its actual
posted count) and all outgoing ACKs are satisfied. Only then are local sends
drained, counters advanced, and the next window posted. At depth1 the one-QP
case retains stop-and-wait behavior. At most eight updates per QP are
outstanding, below the existing 64 compact credits. The stable per-QP target
is unchanged, including first-use command binding followed by compact +1
updates. No provider, DUMP policy, queue, mailbox, compact credit limit or
source lifetime is enlarged or bypassed.

A faster QP cannot satisfy a slower QP's target. A peer can be ahead by a
window; observing a later monotonic value on the **same** QP is safe because
its receives are ordered. A shared aggregate counter would not provide that
guarantee. Header and payload exchanges retain separate consumption barriers;
their counters and stable accumulation targets persist across phases/epochs.
Ready counts for all
native token-chunk QPs are published only after the whole payload is visible.
A closing local IPC and paired-network barrier ensures
expert input and network landing buffers are consumed before the next pair.
No CPU relay or hidden receiver-service contract is introduced.

## Stage evidence and performance qualification

The existing Python benchmark retains its workload, warmups, L2 flushes,
GPU barriers and separate dispatch/combine profiling passes. Staged MRC now
requires every expected CUDA activity, not merely one exchange event:
dispatch has pack/control/exchange/forward/metadata; combine has
control/remote-reduce/exchange/local-reduce/finish. Per-launch chronological
CUDA activities disambiguate stages sharing the same worker-kernel name.
Missing/extra activities, invalid exchange/finish positions, a missing whole iteration, nonpositive/nonfinite
durations, and incomplete aggregate launch counts fail timing qualification.
All ranks agree capture completeness before rank zero prints `[stage-timing]`
JSON with per-stage average/min/max microseconds, launch counts,
expected/observed activity totals and validated rank count.
Stage durations are rank zero's samples, not a rank-wise timing average.
CPU correlation durations are excluded. This does not claim that Kineto
stage samples are application CPU wall time or simultaneous critical-path
measurements across ranks.

Compare the same exact workload/topology first with Explicit, then with the
opt-in Implicit policy. Retain raw receipts and exact source/binary identity,
correctness and memcheck results, phase CUDA-event timing, and stage evidence.
Bounded exchange concurrency is an implementation optimization, not a measured
speedup claim. Multi-CTA data workers likewise require fresh GPU correctness,
sanitizer and per-rank timing qualification; host tests alone prove neither
DMA visibility nor a performance improvement.

All referenced buffers, the runtime and its communicator must remain alive
until local and peer GPU work completes. Synchronize before destruction.

## HCA selection and qualification boundary

MRC uses RDMA0 from each rank's configured `MSCCLPP_HCA_DEVICES` list.
Choose the NIC whose Data Direct engine is actually attached to that physical
GPU; CUDA/NIC ordinal equality is not a valid general rule. Paired ranks must
use mutually reachable rails. This code does not configure or guess a mapping.

The suite-integrated `EpMrcGatewayTest` references check payloads, counts,
deduplicated rank routes, dropped/out-of-range routes, masked metadata,
weights, both wire types, weighted combine, changing/empty/asymmetric traffic,
credit turnover and repeated reuse. Test selection, compilation, or clean
sanitizer initialization is not payload qualification; retain the exact
topology/provider/format and actual result when reporting a run.
