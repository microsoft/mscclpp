# GPU-Initiated PortChannel with GPUNetIO

By default, `PortChannel` operations over InfiniBand are pushed by GPU threads into a FIFO and posted to the NIC by the
host proxy thread of a `ProxyService`. With the optional GPUNetIO backend, GPU threads build the RDMA work requests and
ring the NIC doorbell themselves through [DOCA GPUNetIO](https://github.com/NVIDIA-DOCA/gpunetio) (GDAKI), removing
the proxy from the data path. Select the backend per endpoint with `EndpointConfig::Ib::Mode::Device`, then
construct the channel owner with a Device semaphore and extract a Device-typed GPU handle. Posting methods
allocate their shared-memory WQE scratch internally.

## Build

The backend is built automatically for CUDA builds with InfiniBand support (`MSCCLPP_USE_IB=ON`, the default); no
extra CMake option is needed. ROCm builds and builds with `MSCCLPP_USE_IB=OFF` skip it. At configure time, CMake
fetches the GPUNetIO sources (see `cmake/GpuNetIo.cmake`) and compiles them into `libmscclpp`.
To build without network access, point CMake to a local checkout of the same revision:

```bash
cmake -DFETCHCONTENT_SOURCE_DIR_GPUNETIO=/path/to/gpunetio ..
```

The GPUNetIO license is installed to `share/licenses/mscclpp/gpunetio`.

## Isolated SDK RCX qualification

`MSCCLPP_BUILD_DOCA_MRC=ON` additionally builds the internal `mscclpp_doca_rcx` resource target
and, with tests enabled, `doca_rcx_tests`. This is a staged resource-lifecycle qualification path,
**not** an implementation of the public Device channel backend. The existing backend remains unchanged.
It requires the DOCA SDK host libraries and GPUNetIO SDK headers/runtime, including `doca_verbs_mp.h`
with RCX support. Use `MSCCLPP_DOCA_ROOT` for a non-default SDK prefix; missing components fail configuration.
The legacy `MSCCLPP_USE_MRC` option must remain OFF.

The test executable deliberately does not link `libmscclpp`: its embedded OSS GPUNetIO symbols and
descriptor layouts are incompatible with the SDK. Do not link the SDK resource target into an
application using that OSS backend. No SDK headers or binaries are redistributed by this target.

On two explicitly reserved, RCX-capable participants, set `CUDA_VISIBLE_DEVICES` to the chosen GPU and
`MSCCLPP_DOCA_HCA` to each participant's exact HCA, then launch `doca_rcx_tests` with two MPI ranks and
`--exact-filter=DocaRcxTest.CreateConnectExportAndRelease`. The current qualification uses port 1,
GID index 3 and RCX subtype 0. MPI must use an independently working control transport, such as TCP.
The test creates, connects, queries and exports SDK QPs with remote reads and atomics disabled,
then verifies teardown preserves the caller-owned verbs context and PD. It posts no GPU transfers.
The SDK requires a positive read/atomic capacity value (1 here); this does not enable access:
remote-read permission is disabled and the atomic mode is explicitly `NONE`, both checked by QP query.

`DocaRcxMemory` registers payloads on that same caller-owned verbs PD using PCIe DMA-BUF export
and mlx5 Data Direct, as in the SDK's RCX sample. It has no ordinary-MR fallback. A retained CUDA
allocation owner covers the registration lifetime; registration expands to system-page boundaries
within that allocation, while exchanged views retain the requested logical address and bounds.
Allocations that cannot contain the aligned range are rejected. The PD/context must outlive the memory.
The hardware MR covers page padding too; logical bounds are enforced by views, not a separate hardware key.
Callers must finish all GPU/NIC use before closing the registration.
`DocaRcxTest.DataDirectLogicalSubranges` checks aligned, offset and cross-page registrations,
logical bounds and allocation lifetime without posting transfers.

The detail CUDA header `mscclpp/doca_rcx_primitives.hpp` provides a minimal SDK-only GPU path.
One exclusive GPU thread owns a handle. `put` issues a Write-with-Immediate and admits up to
`DocaRcxConfig::maxOutstanding` operations (default 1, bounded by queue depth).
`flush` retires all admitted operations under one deadline before source reuse.
Initialize immutable notification RQ descriptors once, then run `receive` progress on the peer.
Successful receive CQ polling acquires payload visibility, publishes the CQ consumer DBR, and
replenishes RQ credits. CQ overrun checking remains enabled.
`receiveBatch` expects consecutive 32-bit immediate tokens (including modulo-32-bit wrap),
uses one deadline for the entire batch, and publishes CQ/RQ doorbells once per batch.
Callers must arrange receive progress and acknowledge remote-slot consumption before reusing
the peer's unread destination storage; local flush alone permits only local source reuse.
`DocaRcxTest.GpuWindowWrap` validates GPU-visible payloads and guards with windows 8 and 64,
partial final batches, full-window backpressure, CQ/RQ ring reuse and 16-bit WQE counter wrap.
Its acknowledgments are ordinary Write-with-Immediate operations, not remote atomics.

`signal` sends an aligned, caller-prepared 64-bit staging word with a typed notification.
Keep each staging word immutable until flush. `receiveSignal` acquires the CQ, validates the
entire expected token (not only its low 32 bits), and release-publishes an absolute value to
`DocaRcxSignalState`. Use strictly increasing tokens for new payload visibility, with one publishing
owner. `waitDocaRcxSignal` uses an acquire load and a bounded deadline for other GPU consumers.
These state operations are local GPU/system-scope atomics, never NIC remote atomic operations.
Mailbox storage must remain stable until receiver consumption is acknowledged.
`GpuFullWidthSignal` checks another warp's payload visibility, same-low-32-bit token rejection,
source reuse and a local wait deadline without posting network work.

`accumulate` sends an aligned 64-bit delta with a separate typed notification.
`receiveAccumulation` acquires that notification and applies the delta using a bounded,
receiver-local system-scope CAS loop. Multiple QP owners may accumulate into the same state;
do not mix absolute signal publishers with these writers. Overflow returns a sticky
`-EOVERFLOW` without changing the target. A zero delta is a valid no-op, not a new visibility
generation for counter waiters. Receipt/application is not established by the sender's local flush,
and failed or uncertain operations must not be replayed automatically.
`GpuFullWidthAccumulation` covers zero and large deltas, 32-bit carry, overflow without mutation,
another warp's payload visibility, and concurrent updates from two QPs. No NIC atomics are posted.

All device methods return explicit status codes. Polling uses a finite nanosecond deadline;
completion/protocol errors are sticky and require QP recreation, not retrying the failed operation.
Callers must quiesce both GPU and NIC use before releasing QPs or registrations; a timeout does
not establish completion. The internal `GpuPutFlush` test validates GPU-produced payloads in both
directions and immediate source reuse after flush. `GpuReceiveDeadline` tests an empty receive
without posting network work. The resource-only option does not select or replace the public Device backend.

Resource-only primitives do not automatically insert the public backend's receive-DMA consistency
barrier described below. Their existing qualification does not cover sustained large-payload
consumption inside running GPU kernels; such consumers require explicit receiver-side DMA synchronization.

## SDK-only public DOCA MRC backend

`MSCCLPP_USE_DOCA_MRC=ON` instead selects a separate SDK-only build of `libmscclpp`, its static
library and the public `PortChannel` Device backend. The entire bundled OSS
GPUNetIO build/header graph is omitted; do not load this variant alongside an OSS-backed
`libmscclpp` or compile consumers against the other variant's handle layout. SDK headers/runtime,
CUDA, mlx5 Direct Verbs and RCX subtype 0 support are required. `MSCCLPP_USE_MRC` remains OFF.
Point `MSCCLPP_DOCA_ROOT` at the SDK prefix; consumers using the CMake library target inherit the
SDK include paths and `MSCCLPP_USE_DOCA_MRC` definition. Independently built consumers must supply
that definition and the matching external SDK include/library paths themselves.

Select `EndpointConfig::Ib::Mode::DocaMrc` on **both** GPU endpoints, then construct the semaphore
and Device PortChannel as in the native example below. Python exposes the same mode as `IbMode.DocaMrc`.
Native `Device` mode is rejected in this
variant, and `DocaMrc` is rejected in default builds. Mixed endpoint modes are rejected before
connecting/posting. Neither NIC remote reads nor NIC remote atomics are enabled or posted.

```cpp
cfg.device = {mscclpp::DeviceType::GPU, gpuId};
cfg.ib.mode = mscclpp::EndpointConfig::Ib::Mode::DocaMrc;
// In the single GPU thread owning the QP:
channel.putWithSignal<decltype(channel)::Concurrency::Exclusive>(offset, bytes);
channel.flush<decltype(channel)::Concurrency::Exclusive>();
// The peer's QP owner drives receive progress through channel.wait() or channel.poll().
```

Only **one exclusive GPU thread per QP** may post or drive progress. Specify
`Concurrency::Exclusive` on posting/flush methods; the default `Device` and `Block` modes
fail explicitly, including in Release builds. Different channels sharing a connection share
that QP owner. Other GPU consumers may acquire-observe receiver-local signal/counter words,
but may not call that QP's wait/poll/post methods concurrently.

GPU registration reuses aligned PCIe DMA-BUF Data Direct registration with logical bounds and
no ordinary-MR fallback. Source/destination descriptors must represent GPU memory on the
appropriate endpoint. Public `RegisteredMemory` retains its context/PD, **not** the application's
raw allocation. Keep every allocation and registration alive until bilateral GPU/NIC quiescence.
Small registered semaphore tokens and private control buffers use retained, padded, aligned GPU
allocations rather than the NVLS token pool.

Finish all registrations and semaphore/channel construction before extracting any final GPU
handles with `channel.deviceHandle<mscclpp::PortChannelBackend::Device>()`. The CPU-side
`mscclpp::PortChannel` owner is non-template and does not publish an SDK handle during construction.
Each QP's first handle extraction snapshots a bounded logical GPU-region whitelist.
Later extraction rejects a changed registration set; it never replaces a table a running kernel
could retain. Keep **all** snapshotted registrations alive through GPU use, not just the two
regions bound to one channel.

Data puts use Write-with-Immediate. Signals and accumulations use a 64-slot immutable command
ring carrying a full-width sequence, target address/key and 64-bit delta. After acquiring the
receive CQ, the QP owner validates the logical target and applies a **receiver-local**
system-scope GPU atomic addition. Public signed additions preserve native modulo-2^64 behavior,
including negative operands; this intentionally differs from the overflow-rejecting unsigned
qualification primitive. Semaphore generations must not wrap 64 bits.

Cumulative full-width Write-with-Immediate acknowledgments report command application. Reusing
a command slot requires both local WQE completion and peer acknowledgment. Acknowledgment receive
slots are protected by the same 64-command credit window, separated from cached owner state;
transmit staging remains immutable until local completion. Explicit C++/system fences order payload
and WQE publication. Receive CQ acquisition alone does not establish visibility of concurrent
Data Direct writes to a running GPU kernel. Before consuming each received notification, the owner
completes the SDK's local DUMP memory-consistency readback using a reserved control-buffer byte.
A separate, self-connected SDK QP carries only these local DUMPs, so visibility cannot wait behind
network SQ/RNR progress. The same exclusive GPU owner services both QPs; neither remote reads nor
NIC atomics are enabled. This adds a local NIC completion per receive and increases small-message
overhead. DMA mailbox words then use L1-bypassing loads; the SDK's `L1::no_allocate` policy alone does
not prevent stale L1 hits. Independently built GPU consumers must be rebuilt with the matching
SDK-only library and headers. `wait`, `poll`, posting backpressure
and `flush` all pump receive/SQ progress and pending acknowledgments. Public `flush` drains local
requests **and** waits for peer command application, a stronger condition than native local-only
flush. Both QP owners must remain able to make progress. This control acknowledgment does not
mean the peer application has consumed payload storage: arrange a separate application handshake
before overwriting its unread destination slots.

Public waits/backpressure use a five-second wall-clock deadline, with nonnegative `maxSpinCount`
as an additional bound. Negative spin counts do not disable that deadline. Errors remain sticky,
print their status and trap even in Release. A timeout/error is not quiescence: preserve owners,
reconcile both participants and recreate the QP rather than replaying uncertain operations.
Host-side Connection writes/signals/accumulation/flush are rejected.

With tests enabled, `doca_mrc_port_channel_tests` links the actual SDK-only `libmscclpp` and uses
real Context/Endpoint/Connection/PortChannel objects. Its supported MRC cases cover bidirectional
1-byte through 1-MiB GPU payloads, guards, another warp's signal-acquire visibility, immediate source
reuse after flush, windows 8/64, partial batches, control-ring and 16-bit WQE wrap, full-width
semaphore carry, signed accumulation and sustained 1-MiB/window-8 transfers with per-message payload,
guard and immediate source-reuse checks in both directions. These are correctness checks, not native-backend
performance-regression claims. Select only these exact tests on explicitly reserved, qualified
participants; do not run the existing native Device/atomic tests as MRC assertions.

The existing two-rank `mp_unit_tests` performance framework also has SDK-only
`PortChannelOneToOneTest.PingPongPerfIbDocaMrcMode` and
`PortChannelOneToOneTest.BandwidthIbDocaMrcMode` cases. Run each with `--exact-filter=<full-name>`,
`--only-perf-tests` and `--ib_gid_index=3` on qualified participants. Both use a single network
QP and one exclusive GPU owner per rank; its separate local DUMP QP carries no network traffic.
The fixture uses retained CUDA allocations rather than NVLS virtual-memory buffers and publishes
handles only after registrations and semaphore construction. No host proxy is started for these cases.
The SDK cases launch 256 threads per block to fit register usage; existing native cases retain 1,024.
Use `MSCCLPP_HCA_DEVICES` to select the same exact HCA as `MSCCLPP_DOCA_HCA`.

Ping-pong reuses the existing checked 4-byte kernel with 1,000 warmup and 1,000 measured iterations.
Its `us/iter` is the existing host-timed ping-pong metric, including launch, synchronization and the
final bootstrap barrier, not a pure one-way NIC latency. Bandwidth reuses the existing bidirectional
`signal/wait/putWithSignal/wait` loop: 10 warmup and 1,000 measured iterations for payloads from
1 KiB through 128 MiB. Its decimal `GB/s` numerator counts bytes in **one direction**, not the sum
of both directions. The SDK path additionally drains final local work and command acknowledgments
before kernel exit; this is included in timing. Rank/index-specific payload initialization and final
validation of both buffer halves run outside bandwidth timing. These measurements include the
SDK receive-consistency and software-command costs and are not directly equivalent to native
local-only flush or an unconstrained streaming bandwidth test.

The same framework provides `SingleQpBandwidthIbDocaMrcMode`, `TwoQpBandwidthIbDocaMrcMode`
and `MultiQpBandwidthIbDocaMrcMode` in `PortChannelOneToOneTest` for 1, 2 and 4 network QPs
on the selected HCA. These reuse the multi-QP setup with one 256-thread block per QP,
one exclusive posting thread in each block and no host proxy. Each QP independently runs
`putWithSignal/wait`; there is no per-iteration QP-0 handshake or cross-QP block barrier.
The host synchronizes ranks before timing, and every QP flushes before its block exits.
Existing host-backend loops retain their original synchronization. Each QP retains its own local
DUMP consistency QP. The SDK cases use separate send/receive halves, QP/rank/index-specific
payloads, and validate both halves of every QP outside timing. Each payload size uses
100 warmup and 1,000 measured iterations, with final local drains included in timing.
Sizes range from 1 KiB to 128 MiB **per QP**; the reported size and decimal `GB/s` aggregate
all network QPs in **one direction during simultaneous bidirectional traffic**. These
are independent connections, not multiple threads sharing one QP. Select an individual
case by its full name with `--exact-filter`; `--filter=QpBandwidthIbDocaMrcMode
--only-perf-tests` selects all three. The QP factory selector below applies to all of them.

### Selecting the DOCA MRC QP creation API

The DOCA MRC backend creates RCX QPs directly with `doca_verbs_qp_create()` by default.
To additionally build the experimental native-MRC creation/export path:

```bash
cmake -S . -B build-sdk \
  -DMSCCLPP_USE_CUDA=ON \
  -DMSCCLPP_USE_DOCA_MRC=ON \
  -DMSCCLPP_DOCA_MRC_NATIVE_EXPORT=ON \
  -DMSCCLPP_USE_MRC=OFF \
  -DMSCCLPP_DOCA_ROOT=/path/to/doca-sdk
cmake --build build-sdk -j
```

This requires the matching native `mrc.h` headers and `libnv_mrc`, in addition to the SDK components.
With that option enabled, select either factory in the same binary:

```bash
export MSCCLPP_DOCA_MRC_QP_FACTORY=doca  # Direct DOCA creation; also the default when unset.
export MSCCLPP_DOCA_MRC_QP_FACTORY=mrc   # Native mrc_create_qp(), then SDK GPUNetIO export.
```

Set the variable before creating QPs/endpoints and propagate it to every MPI rank.
It selects both the network QP and the local DUMP consistency QP. Both factories use the
same SDK GPU posting/receive path, aligned Data Direct registration, exclusive GPU owner,
and PortChannel command/acknowledgment protocol; neither uses a host proxy.
Changing the variable does not convert an existing QP. Empty/unknown values fail explicitly,
and selecting `mrc` without the build option fails rather than falling back.

Native MRC creates and connects its own QPs/CQs. A bundled, thread-local, passive capture helper
observes the internal `doca_verbs_qp_create@EXPERIMENTAL` call without changing its arguments.
The backend requires exactly one captured external RCX QP with the same QPN as `mrc_get_qpn()`,
exports its send and receive queues/CQs through `doca_gpu_verbs_export_qp()`, and verifies write-only RTS state.
Native MRC retains ownership of its resources; the GPU export is released before native teardown.
CPU posting/polling must not be mixed with GPU ownership of those queues.

This is experimental: the installed native MRC API has no public underlying-DOCA-QP getter.
It depends on same-thread native creation through an interposable SDK symbol and compatible
native/SDK versions; capture/export failures are reported, never retried with another factory.
CMake links `libmscclpp_doca_mrc_capture` before SDK verbs and installs it beside `libmscclpp`.
Keep that helper and `libnv_mrc` available at runtime, even when selecting `doca` in an
MRC-export-enabled build. No `LD_PRELOAD` or legacy MRC/OSS shim is needed.
Leave `MSCCLPP_DOCA_MRC_NATIVE_EXPORT=OFF` (the default) to avoid the native library/capture dependency entirely.
The option also works with isolated `MSCCLPP_BUILD_DOCA_MRC` resource tests.

### Migrating the public DOCA backend names

The public backend is named **DOCA MRC**. RCX remains the SDK QP type and the name
of low-level resource classes and qualification tests; it is not the public endpoint mode.

| Previous name | Current name |
| --- | --- |
| `MSCCLPP_BUILD_DOCA_RCX` | `MSCCLPP_BUILD_DOCA_MRC` |
| `MSCCLPP_USE_DOCA_RCX` | `MSCCLPP_USE_DOCA_MRC` |
| `MSCCLPP_DOCA_RCX_MRC_EXPORT` | `MSCCLPP_DOCA_MRC_NATIVE_EXPORT` |
| `MSCCLPP_DOCA_RCX_QP_FACTORY` | `MSCCLPP_DOCA_MRC_QP_FACTORY` |
| `EndpointConfig::Ib::Mode::DocaRcx` | `EndpointConfig::Ib::Mode::DocaMrc` |
| `mscclpp/doca_rcx_backend.hpp` | `mscclpp/doca_mrc_backend.hpp` |
| `doca_rcx_port_channel_tests` | `doca_mrc_port_channel_tests` |
| `*IbDocaRcxMode` performance cases | `*IbDocaMrcMode` performance cases |

Use a fresh build directory or remove the obsolete CMake options from its cache.
Obsolete build options, the old consumer build macro and the old QP-factory environment
variable fail explicitly rather than silently selecting a different backend or factory.
Rebuild consumers against the matching library and headers. The legacy `MSCCLPP_USE_MRC`
shim option is unchanged and remains OFF for the DOCA MRC backend.

## Native OSS backend requirements

- A Hopper or newer NVIDIA GPU and an RDMA NIC with a BlueFlame UAR
  (`DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF`). Device code must target `sm_90` or newer.
- RDMA atomics on both sides for `accumulate`; a GPUNetIO endpoint cannot connect to an endpoint in `HostNoAtomic`
  mode.
- The local endpoint must be on a GPU (`EndpointConfig::device.type == DeviceType::GPU`).

## Native OSS backend usage

Create the connection with `EndpointConfig::Ib::Mode::Device` and construct the `PortChannel` directly from the
semaphore and registered memories. This selects the Device backend; no `ProxyService` is needed:

```cpp
mscclpp::EndpointConfig cfg;
cfg.transport = mscclpp::Transport::IB0;
cfg.ib.mode = mscclpp::EndpointConfig::Ib::Mode::Device;
auto connection = communicator->connect(cfg, remoteRank).get();

auto localMem = communicator->registerMemory(buff, bytes, mscclpp::Transport::IB0);
communicator->sendMemory(localMem, remoteRank);
auto remoteMem = communicator->recvMemory(remoteRank).get();

auto semaphore = std::make_shared<mscclpp::PortDevice2DeviceSemaphore>(*communicator, connection);
mscclpp::PortChannel channel(semaphore, remoteMem, localMem);
auto deviceHandle = channel.deviceHandle<mscclpp::PortChannelBackend::Device>();
```

In Python, use an `IbMode.Device` connection and the same registered memories:

```python
from mscclpp import PortChannel, PortDevice2DeviceSemaphore

semaphore = PortDevice2DeviceSemaphore(communicator, connection)
channel = PortChannel(semaphore, remote_memory, local_memory)
handle = channel.device_backend_handle()
handle_bytes = handle.raw
```

`device_handle()` keeps its Host-backend behavior. `device_backend_handle()` selects Device and
rejects a Host channel; both methods return non-owning GPU handles. Keep the channel and buffers alive during GPU use.

Select the backend explicitly with `channel.deviceHandle<Backend>()` or `mscclpp::deviceHandle<Backend>(channel)`.
The result type is `PortChannelDeviceHandle<Backend>` (also `mscclpp::DeviceHandle<mscclpp::PortChannel, Backend>`).
See the [API reference](../cpp_api.rst) for selector requirements and source migration.

Keep the channel and application buffers alive during GPU use. Channel copies share the semaphore owner and counter;
creating a separate semaphore creates an independent counter.

Default owners are unassigned, and handle extraction throws `InvalidUsage` until a valid channel is assigned.
Host construction rejects null semaphore owners or proxies. Device construction rejects null or moved-from Port
semaphore owners and uninitialized or incompatible memory registrations. Port handle extraction also rejects a
moved-from Port semaphore. Raw GPU handles start at zero but require valid state before use; Host registry ID0 is valid.
The selected backend and initialized memory bindings must match the channel; otherwise extraction throws `InvalidUsage`.

Exclusive-mode operations automatically use internal shared-memory WQE slots for BlueFlame submission when the
transfer fits `device_.blueFlameLimit` (default: 512 KiB) and the calling thread has a slot:

```cpp
__global__ void send(mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Device> channel, size_t bytes) {
  using Concurrency = mscclpp::PortChannelDeviceHandle<>::Concurrency;
  if (threadIdx.x != 0) return;
  channel.putWithSignal<Concurrency::Exclusive>(0, bytes);
  channel.flush<Concurrency::Exclusive>();
}

// One block exclusively owns this QP.
send<<<1, 32>>>(deviceHandle, bytes);
```

Handles do not store shared-memory pointers and can be loaded directly from constant or global memory. Operations
without an available slot, or transfers above `blueFlameLimit`, use regular doorbell submission without WQE staging.

In the kernel, `put`, `signal`, `putWithSignal`, `putWithSignalAndFlush`, `flush`, `accumulate`, `wait` and `poll`
behave as for proxy-backed channels. `flush` waits for the local completion of all work requests posted on the queue
pair.

`signal` and `accumulate` use an RDMA atomic fetch-and-add, which allows any number of writers to the same word.
Device-mode channels also provide `putWithAccumulate`, a put followed by an accumulate, posted together;
`putWithSignal` is `putWithAccumulate` on the semaphore. The responder applies an atomic only after placing the data
of earlier RDMA writes on the same queue pair, so observing the updated word guarantees that those writes are visible.
A plain RDMA write gives no such guarantee, even with strong ordering, because packets may be placed out of order at
the responder.

Only `port` and `gidIndex` of `EndpointConfig::Ib` are used in this mode; queue sizes are chosen by the backend.
Small `put` and `putWithSignal` payloads are embedded in the work request rather than read separately by the NIC.

Callers must make source data ready before `put` or `putWithSignal`, synchronizing with its producers as needed.
These operations rely on DOCA's queue-publication release ordering rather than adding a full system fence for
every submission. Keep non-inline source buffers unchanged until their transfers complete.

### Queue pair concurrency and BlueFlame configuration

Channel handles expose a nested `Concurrency` type (`mscclpp::PortChannelDeviceHandle<>::Concurrency`).
The type is defined in `BasePortChannelDeviceHandle<>` in `port_channel_device.hpp` and shared by both backends.
For device-backed channels it describes concurrent access to the underlying queue pair, not ownership of the
PortChannel object. The default is `Concurrency::Device`, allowing callers across the device. Callers may instead
select `Concurrency::Block` for callers confined to one thread block, or `Concurrency::Exclusive` when the caller
serializes access, as a template argument to posting and `flush` methods.

Host-backed channels accept the same template argument but only support `Concurrency::Device`; other values produce
a compile-time error. Calls without an explicit template argument continue to use `Device` for either backend.

`device_.blueFlameLimit` controls the maximum payload size (in bytes) submitted through BlueFlame (default:
`kDefaultBlueFlameLimit = 512 * 1024`; set to `0` to disable BlueFlame or adjust it to change which transfer sizes use
BlueFlame). Payloads above this limit write their WQEs directly to the GPU-resident send queue and ring the regular
doorbell, matching NCCL GIN's `submit_db` path.
Only `Concurrency::Exclusive` operations submit through BlueFlame. The NIC executes a BlueFlame work request directly
only if all earlier ones were already submitted, which concurrent callers cannot ensure without serializing each
other, so `Block` and `Device` operations always ring the regular doorbell.

### Exclusive-mode per-block thread capacity

Device-backend posting methods (`put`, `signal`, `putWithSignal`, `putWithSignalAndFlush`, `accumulate`, and
`putWithAccumulate`) accept an optional second template argument `MaxExclusiveThreadsPerBlock` that configures how many
threads per block can concurrently post in `Concurrency::Exclusive` mode with BlueFlame (each slot uses 64 bytes of
shared memory). The default is 32 threads (2 KiB per block); pass a custom count such as
`channel.put<Concurrency::Exclusive, 8>(...)`, or `0` to disable BlueFlame without allocating scratch.

The default slot index is the linear thread index, including all three block dimensions. Posting methods accept an
optional `slotIdx` (`-1` selects the default); out-of-range indices fall back to regular doorbells. For example:

```cpp
using Concurrency = mscclpp::PortChannelDeviceHandle<>::Concurrency;
channel.put<Concurrency::Exclusive, 8>(dstOffset, srcOffset, bytes, slotIdx);
channel.signal<Concurrency::Exclusive, 8>(slotIdx);
```

For `put` and `putWithSignal`, specify both source and destination offsets when passing an explicit index, avoiding
ambiguity with the existing two-argument overloads. For `putWithSignalAndFlush`, the index follows `maxSpinCount`.

Slots are 64 bytes, 16-byte aligned, and shared across all calls with the same `MaxExclusiveThreadsPerBlock` in a
block. Concurrent posting threads must use distinct indices, even when they own different QPs. BlueFlame waits for
async source consumption before returning, so one thread can reuse a slot sequentially across QPs without an extra
barrier or flush.
Prefer one capacity per kernel: different capacities instantiate separate scratch arrays. Scratch is statically
allocated for compiled BlueFlame paths, so runtime doorbell fallback does not reduce its footprint. Large capacities
must respect the kernel's shared-memory limits; `Block` and `Device` operations do not use this scratch.

## Limitations

- CQ initialization has known upstream error-handling issues when its CUDA copy fails; see
  [NVIDIA-DOCA/gpunetio#23](https://github.com/NVIDIA-DOCA/gpunetio/issues/23). No local workaround is applied.
- Host-side `Connection` operations (`write`, `updateAndSync`, `accumulate`, `flush`) and `Host2DeviceSemaphore::signal`
  are not supported on GPUNetIO connections and throw `InvalidUsage`.
- On RoCE devices only port 1 is supported (the pinned DOCA GPUNetIO resolves the destination MAC on port 1).
- `accumulate` requires an 8-byte-aligned destination offset.
