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

### Opt-in SDK-backed atomic-free PortChannel

`MSCCLPP_GPUNETIO_SDK=ON` selects the SDK host/device ABI instead of embedding the OSS GPUNetIO sources.
Use matching DOCA SDK 3.2 headers and runtime libraries on every participant and consumer:

```bash
cmake -S . -B build-sdk -DMSCCLPP_GPUNETIO_SDK=ON \
  -DMSCCLPP_DOCA_SDK_ROOT=/path/to/doca -DMSCCLPP_BUILD_TESTS=ON
cmake --build build-sdk --target mp_unit_tests -j2
```

Select `EndpointConfig::Ib::Mode::DeviceNoAtomic`, construct a `PortDevice2DeviceSemaphore` and `PortChannel`
with the real communicator's connection and registered memory, then extract
`deviceHandle<PortChannelBackend::DeviceNoAtomic>()`. This path uses the Context's existing protection domain,
registrations, resource ownership and TCP bootstrap; it does not require a host proxy.
The SDK and OSS provider builds are mutually exclusive. Consumers must inherit the SDK include directories and
`MSCCLPP_GPUNETIO_SDK` definition from the library target, or supply them explicitly when compiling manually.
The default OSS build is unchanged; atomic `Mode::Device` is explicitly unavailable in the opt-in SDK build.

Receive visibility is a separate per-endpoint policy, not another backend:

```cpp
mscclpp::EndpointConfig config;
config.transport = mscclpp::Transport::RDMA0;
config.ib.mode = mscclpp::EndpointConfig::Ib::Mode::DeviceNoAtomic;
config.ib.receiveVisibility = mscclpp::ReceiveVisibility::Explicit;  // Default: DUMP-based payload visibility.
// On hardware/allocations qualified for implicit visibility:
// config.ib.receiveVisibility = mscclpp::ReceiveVisibility::Implicit;
```

`DeviceNoAtomicNative` is replaced by `DeviceNoAtomic` plus `ReceiveVisibility::Implicit`.
Implicit visibility is rejected for other modes/transports. Each peer chooses its own local receive policy;
the endpoint wire encoding and immediate protocol remain compatible with the previous version-3 implementation.

The initial SDK mode requires mlx5 Data Direct, CUDA >=12.8 and SM90+. GPU registrations on a Data Direct device
must use PCIe DMA-BUF mapping and Data Direct MRs; unsupported mappings fail instead of silently falling back.
One semaphore binding is allowed per connection lifetime, and one GPU owner exclusively posts/progresses each QP.
Channel copies share that owner and its persistent 64-bit counters; they are not independent QP owners.
`put`, `signal`, `putWithSignal`, `putWithSignalAndFlush`, `poll`, `wait` and `flush` are supported,
including signal-only and unaligned byte transfers up to one 32-bit-length work request.
Concurrent posting is not supported. Both peers must negotiate immediate protocol version 3;
mixed host/atomic peers and invalid protocol records are rejected before kernels run.

Each notification validates the receive opcode and the low 30 bits of the next sequence, including wrap.
The remaining immediate bits distinguish ordinary notifications, general/compact accumulation and acknowledgments.
Send completion, BlueFlame shared-source lifetime, receive credits and error/timeout checks remain enforced in Release.
`ReceiveVisibility::Explicit` defaults to a one-byte DUMP on a separate self-connected QP before publishing receive completion.
`ReceiveVisibility::Implicit` selects hardware/allocation-qualified visibility; a receive CQ alone is
not a general payload-publication guarantee. Qualify correctness and stress on the actual allocation and hardware
before using Implicit visibility. There is no guarantee that standalone prototype latency survives integration.

`accumulate(offset, delta)` and `putWithAccumulate(dstOffset, srcOffset, bytes, accOffset, delta)` support
aligned 64-bit destination words with signed modulo-2^64 addition. General updates send a full-width command to a
single-slot registered mailbox; the receiving GPU validates its sequence, address, key and logical registration
bounds, then applies a local system-scope GPU atomic addition. No NIC atomics are used. Command metadata always
uses the conservative DUMP visibility path, including with Implicit visibility. Payload writes preceding the command on
the same QP become visible before its release addition. A zero delta remains a command, not a semaphore signal.

After a validated `+1` command binds a target, repeated `+1` updates to that address/key use a compact immediate
without command metadata. Other deltas retain the general path without clearing the cached binding; changing
the `+1` target rebinds through a general command. Up to 64 updates may await application acknowledgments.
Compact `putWithAccumulate` carries the notification on its payload WRITE rather than posting a separate command.
Compact receives retain the DUMP with Explicit visibility; Implicit visibility relies on the qualified platform.
The first binding and every general command still DUMP metadata in either mode.
Compact application acknowledgments are cumulative and deferred until receive-idle or an explicit
`flush()`/`flushAccumulates()`, allowing a reply to be posted first. Both flush operations publish already-applied
incoming updates' ACKs; only `flushAccumulates()` waits for peer application of outgoing updates.

The receiving exclusive QP owner must call `progress()`, `poll()` or `wait()`; merely polling the destination
counter does not execute commands. `progress()` services one CQE without consuming a semaphore notification.
Control completions never satisfy `poll()`/`wait()`, and notifications encountered during command backpressure
remain pending for those calls. Register all target memory before extracting GPU handles, keep those buffers
alive during use, and extract new handles after adding registrations. Handles retain immutable registration
snapshots; old handles do not gain access to newly registered targets.

An accumulation may return before peer application. Reusing the single general-command slot waits for both peer
application acknowledgment and local send completion; both peers must remain able to progress. `flush()` and
`putWithSignalAndFlush()` retain local-only completion semantics. Explicit `flushAccumulates()` waits for peer
application of this owner's posted commands and drains local sends, but does not mean the peer application
has consumed payload storage. Use a separate application handshake before overwriting unread destinations,
and arrange a final command/acknowledgment drain before releasing channels. Same-QP concurrent owners and
unmodified fan-in tests with an idle receiver remain unsupported.

`AccumulatePingPongPerfIbDeviceNoAtomicImplicitVisibility` measures request/reply RTT using an `accumulate(+1)` in
each direction. `AccumulateThroughputPerfIbDeviceNoAtomicImplicitVisibility` measures one-way remotely applied
additions from rank 0 to rank 1, not just command-posting rate. Both use one thread per rank, 100 warmup
iterations and 2,000 measured iterations, include a final `flushAccumulates()`, and validate counters and
application acknowledgments outside the timed interval. The rank-0 host timer includes kernel launch and
GPU synchronization, but excludes the closing bootstrap barrier. Reported additions/s are logical 64-bit
updates, not payload or wire bandwidth. The default tests use the compact cached-target path; corresponding
`AccumulateGeneralPingPongPerfIbDeviceNoAtomicImplicitVisibility` and
`AccumulateGeneralThroughputPerfIbDeviceNoAtomicImplicitVisibility` tests disable compact sending for same-build
comparisons using the identical kernels. `AccumulateImmediateAckPingPongPerfIbDeviceNoAtomicImplicitVisibility` and
`AccumulateImmediateAckThroughputPerfIbDeviceNoAtomicImplicitVisibility` retain compact commands but ACK each update
immediately, isolating acknowledgment scheduling. General updates use a 64-byte command plus acknowledgment and
metadata DUMP; compact updates use an immediate plus acknowledgment. These benchmarks do not characterize fan-in.

The `PingPongIbDeviceNoAtomic*` and `PingPongPerfIbDeviceNoAtomic*` tests run the unchanged stock GPU loop through
the real library. Additional tests cover byte transfers, signal-only operations, sequence wrap, duplicate bindings
and protocol rejection. Experimental standalone targets below remain distinct controls, not production channels.

The SDK build also registers `PacketPingPong[Perf]IbDeviceNoAtomic{ExplicitVisibility,ImplicitVisibility}`,
`BandwidthIbDeviceNoAtomic{ExplicitVisibility,ImplicitVisibility}`,
`{Single,Two,Three,Multi}QpBandwidthIbDeviceNoAtomic{ExplicitVisibility,ImplicitVisibility}`
and `{Single,Two,Multi}QpFlushStressIbDeviceNoAtomic{ExplicitVisibility,ImplicitVisibility}` tests. `Multi` uses four QPs.
Each QP has one GPU owner and its own connection/semaphore; multiple threads on the same QP remain unsupported.
Packet ping-pong uses LL16 in-band flags and plain writes, not receive notifications, so its Explicit/Implicit endpoint
choice does not add a receive DUMP. Bandwidth tests report application payload GB/s per direction; multi-QP labels
show total payload across QPs, not payload per QP. Flush-stress `per-iter/QP` divides wall time by QP count and is
not an independently measured QP latency. Performance bandwidth loops do not validate payload contents; use
the packet and full ping-pong correctness tests separately.

### Isolated MRC packet ping-pong test

The opt-in `doca_packet_ping_pong` target uses the **direct DOCA SDK RCX factory only**. It shares the LL16
packet loop with `PacketPingPongIbDeviceMode` and `PacketPingPongPerfIbDeviceMode`, but does not link the
general PortChannel backend or the open-source GPUNetIO host implementation. The SDK and open-source
host APIs have different ABIs. Existing library and IB behavior are unchanged.

```bash
cmake -S . -B build-packet -DMSCCLPP_BUILD_TESTS=ON -DMSCCLPP_USE_CUDA=ON \
  -DMSCCLPP_BUILD_DOCA_PACKET_TEST=ON -DMSCCLPP_DOCA_PACKET_ROOT=/path/to/doca
cmake --build build-packet --target doca_packet_ping_pong -j2
# Use two reserved nodes, one MPI rank per node, with the selected GPU/NIC on each:
mpirun -np 2 --host NODE0,NODE1 build-packet/bin/doca_packet_ping_pong --correctness --bf off
mpirun -np 2 --host NODE0,NODE1 build-packet/bin/doca_packet_ping_pong --bf on
```

This target requires CUDA >=12.8, SM90+, DOCA SDK 3.2, RCX subtype 0 and Data Direct-capable mlx5 headers/devices.
Make the SDK runtime libraries available to the dynamic loader on both nodes. Defaults are CUDA device 0,
`mlx5_2`, port 1, GID 3 and 1024 threads; use `--help` for overrides. CUDA buffers use mandatory PCIe DMA-BUF
Data Direct registration. SQ/RQ descriptors are host-backed GPU-mapped for the NIC; CQs and doorbell records
are GPU-resident. GPU threads exclusively own posting and progress; there is no CPU proxy.

The GPU path reserves one SQ entry, prepares a **plain RDMA WRITE**, submits it and flushes every 64 sends.
There are no RDMA atomic operations, WRITE-with-Immediate messages, receive-credit pumping, software ACKs,
command exchanges or DUMP/read operations. An unused RQ/CQ is created because SDK QP export requires it.
Queue publication uses system scope. BlueFlame is limited to wire writes <=512 KiB and retains the SDK's
recovery doorbell, global SQ mirror and shared-source drain. The 16-byte wire packet embeds its payload
in the WQE using cache-global loads of the changing packet flags.

Correctness checks 1000 alternating transfers at 8 B, 4 KiB, 4 MiB and 16 MiB payload sizes. Latency uses
8 B payload / 16 B wire packets, with 1,000,000 warmup and 1,000,000 measured alternating transfers by default.
Reported latency is maximum-rank host time **per alternating transfer**, including launch/synchronization
overhead; approximately double it for full RTT. Both ranks drain their send CQs and then rendezvous outside timing
before buffers/QPs are released. Packet waits and send-CQ polls explicitly trap on timeout even in Release;
final verification requires complete send progress and unchanged RQ, GET and DUMP progress.

### Isolated atomic-free full ping-pong test

The same build option also provides `doca_ping_pong`, a test-local, single-owner raw-payload variant of the
full `PingPongPerf` request/reply loop. It is **not** the IB device-mode RDMA-atomic signaling protocol and
is not a general PortChannel backend. It uses the same isolated SDK factory and CUDA allocator as the packet test.

```bash
cmake --build build-packet --target doca_ping_pong -j2
mpirun -np 2 --host NODE0,NODE1 build-packet/bin/doca_ping_pong --correctness --bf off
mpirun -np 2 --host NODE0,NODE1 build-packet/bin/doca_ping_pong --correctness --iterations 10000 --bf on
mpirun -np 2 --host NODE0,NODE1 build-packet/bin/doca_ping_pong --iterations 100000 --warmup 1000 --bf on
```

Each send posts a raw payload WRITE, **waits for its send completion**, then posts an inline 8-byte monotonic
sequence-number WRITE. The loop flushes again after notification. This adds two completion phases per send;
the payload completion is intentional, not an optional latency optimization. Back-to-back payload/token
WRITEs exposed a new token with a partially stale 4 KiB payload in stress testing. Completion-before-notification
must be qualified on the selected hardware; strict registration alone is not a publication guarantee.
The receiver uses a system-acquire token load, then immediately validates every payload element without
retrying stale data. Producer stores use explicit system fences. A validation failure is logged and rejects
the run; token and send-CQ waits are bounded.

Both data and tokens use mandatory Data Direct registration **without relaxed ordering**. Tokens have one
exclusive writer; sequence assignment is not a replacement for multi-writer atomic accumulation. No RDMA
atomics, WRITE-with-Immediate, receive progress, software ACK, GET or DUMP operation is added.

Correctness covers 4 B, 4 KiB, 4 MiB and 16 MiB raw payloads. Latency uses 4 B payload plus 8 B notification
per send. The output's `rdma_data_bytes_per_send=12` counts RDMA data bytes, **not** network-frame bytes or protocol overhead.
By default there are 1000 warmup and 1000 measured ping-pong iterations. Each measured launch of N iterations
has N requests and N-1 replies, matching the full test's final-iteration behavior. Per-rank send counts in the
output include warmup; rank 1 omits one reply per launch.

`us_per_ping_pong_iteration` is maximum-rank host elapsed time divided by N: approximately full RTT,
**not** the packet test's alternating-transfer unit, and must not be doubled. Timing includes kernel launch,
device synchronization, payload generation/validation, producer fences, both completion phases and result
readback. Closing drain/rendezvous is outside timing. `us_per_actual_one_way_transfer` divides the same
elapsed time by 2*N-1; it is a normalized average, not an independently measured directional latency.

When comparing against HostNoAtomic, match the application loop, CUDA allocation, threads, iteration counts
and timing, but state the different signaling protocols: HostNoAtomic uses WRITE-with-Immediate and CPU-to-GPU
signal forwarding. A median of repeated run averages is neither a per-message median nor a tail-latency metric.

## Isolated WRITE-with-Immediate full ping-pong

The same opt-in build also provides `doca_immediate_ping_pong`. It runs the identical full
request/reply helper, CUDA allocation, payload validation, producer fences and timing as
`doca_ping_pong`, but implements `putWithSignal` with one payload WRITE-with-Immediate.
The 32-bit immediate carries a monotonically increasing notification sequence, not application
payload. The exclusive GPU owner polls and validates its receive CQ, then advances its local
notification counter. This is a single-QP benchmark channel, not general accumulation support.

```bash
mpirun -np 2 --host node0,node1 ./build/bin/doca_immediate_ping_pong \
  --nic mlx5_2 --gpu 0 --bf on --visibility dump --correctness --iterations 10000
```

`--visibility dump` is the default: after acquiring the receive CQE, the owner completes a
one-byte local DUMP on a separate self-connected RCX QP before publishing the notification.
There is no intermediate sender payload-completion wait or second network notification WRITE.
`--visibility native` explicitly skips DUMP and relies on qualified native GPUDirect ordering
for the actual CQ/payload mappings. A receive CQ acquire alone does not prove that ordering;
native mode is experimental and must be correctness-qualified on each intended configuration.

Both modes use local send-completion `flush`, matching the IB device/sequence benchmark contract,
not the older MRC backend's stronger peer-software-ACK drain. Receive descriptors are initialized
before either peer sends; receive CQ/RQ credits publish every 16 notifications and fully drain
outside timing. There are no software ACKs, remote reads or RDMA atomics. A 4-byte latency send
has 4 RDMA data bytes plus immediate metadata, not a separate 8-byte token WRITE.
The output retains the full-RTT-like `us_per_ping_pong_iteration` unit and labels visibility policy
and network-write/DUMP counts separately.

### Stock PingPongPerf adapter

`mp_unit_doca_ping_pong_tests` uses the repository test framework and the **unchanged stock
ping-pong device loop**, shared with `mp_unit_tests` through `test/ping_pong.cuh`. Its channel
setup supplies the `putWithSignal`/`wait`/`poll`/`flush` implementation. SDK ABI isolation still
requires a separate executable; this does not add general MRC PortChannel or accumulation support.

```bash
cmake --build build-packet --target mp_unit_doca_ping_pong_tests -j2
mpirun -np 2 --host NODE0,NODE1 build-packet/bin/mp_unit_doca_ping_pong_tests --exclude-perf-tests
mpirun -np 2 --host NODE0,NODE1 build-packet/bin/mp_unit_doca_ping_pong_tests \
  --filter PortChannelOneToOneTest.PingPongPerfIbDocaMrcMode
```

Defaults are visible CUDA device 0, `mlx5_2`, port 1/GID 3, BlueFlame on and conservative DUMP
visibility. Export `CUDA_VISIBLE_DEVICES` and `MSCCLPP_DOCA_STOCK_NIC` on both ranks as needed.
`MSCCLPP_DOCA_STOCK_BF=on|off` controls BlueFlame; `MSCCLPP_DOCA_STOCK_VISIBILITY=dump|native`
selects visibility. Native mode retains the same explicit hardware/mapping qualification boundary.

Performance keeps the stock 4-byte payload, 1024 threads, 1000 warmup and 1000 measured iterations,
mapped-host result flag, and rank-0 steady-clock timing **including the closing MPI barrier**.
That rendezvous uses MPI rather than the stock fixture's core-library TCP bootstrap barrier.
The stock loop's validation, poll limit, barriers and lack of explicit producer fences are preserved.
The adapter kernel has a 1024-thread launch bound to keep the SDK path within the register budget.
Result checks and final queue accounting occur outside the captured timing. Correctness and poll
tests cover 4 B, 4 KiB, 4 MiB and 16 MiB; a separate 20000-iteration-per-size stress test crosses the
16-bit receive doorbell boundary without changing performance settings.

The adapter uses a 16 MiB CUDA allocation plus scratch with mandatory strict PCIe Data Direct
registration, not the stock fixture's NVLS-capable `GpuBuffer` allocation. Report this allocation
difference when comparing HostNoAtomic. `us_per_iteration` is approximately full RTT and must not
be doubled. These fixed-1000, closing-barrier-inclusive results are not the earlier prototype's
100000-iteration, maximum-rank, result-readback-inclusive measurements.

#### Independent stock-loop experiments

`MSCCLPP_BUILD_DOCA_STOCK_EXPERIMENTS=ON` adds seven separate
`mp_unit_doca_stock_<experiment>_tests` targets; the option defaults off and the
ordinary stock target remains the baseline. Each executable enables only one change:

| Experiment | Implementation change |
| --- | --- |
| `native4` | Compile-time native visibility, 4-byte payload and normal-wait specialization |
| `parameters` | Kernel-parameter channel handles instead of constant-memory storage |
| `owner_local` | Owner-private send/receive counters, written back at kernel exit |
| `receive64` | Capacity-bounded receive CQ/RQ publication batches of up to 64 |
| `send16` | Capacity-bounded send-CQ consumer publication batches of up to 16 |
| `cold_paths` | Outlined DUMP and diagnostic/error paths |
| `write4` | Direct four-byte inline WRITE-with-Immediate WQE preparation |

```bash
cmake -S . -B build-packet -DMSCCLPP_BUILD_DOCA_STOCK_EXPERIMENTS=ON
cmake --build build-packet --target mp_unit_doca_stock_native4_tests -j2
```

These targets retain the baseline loop, thread count, validation and timing.
`native4` uses its specialized kernel only for native-visibility, four-byte,
normal-wait launches. Larger payloads, poll and conservative visibility retain
their generic paths. Every `flush` still waits for local send completion;
batching defers only doorbell-record publication, and final drain publishes the tails.
Owner-local state requires one exclusive progress owner and no concurrent state
observer; device faults can bypass its final write-back. NIC-visible queues,
CQEs, doorbells and payload buffers remain in their original memory.

`MSCCLPP_BUILD_DOCA_STOCK_PROFILE=ON` adds `mp_unit_doca_stock_profile_tests`.
It samples every 32nd measured `putWithSignal`, `flush` and `wait`, with timestamp-pair
calibration and per-rank host launch/barrier timestamps. Warmup is uninstrumented.
This executable is diagnostic only: instrumentation changes its kernel footprint.
The first sampled operation must be accounted once rather than extrapolated as a
steady-state sample. GPU timestamps bracket thread 0, and overlapping rank durations
must not be added together. Cross-host wall-clock comparisons require clock-sync evidence.

`MSCCLPP_BUILD_PATH_PROFILE=ON` additionally enables matched pathway diagnostics
in `mp_unit_tests`' stock HostNoAtomic performance test and adds
`mp_unit_doca_path_profile_tests` for the native Lean baseline. Select
`MSCCLPP_PATH_PROFILE_LEVEL=0|1|2`: disabled diagnostics, full-operation GPU
totals, or GPU subphase samples plus CPU proxy/verbs/forwarding totals.
Subphase samples use period 31 to cover the 16-receive publication cadence.
Both retain the original stock loop, allocation policies and completion waits;
HostNoAtomic retains its TCP bootstrap barriers and Lean retains MPI barriers.
Host/GPU timestamps and first-operation totals distinguish startup from steady
state without comparing absolute clocks across nodes. All diagnostic output
and readback follow captured timing. Compare against separate uninstrumented
controls: profiling can perturb register pressure, polling and scheduling, and
overlapping CPU and GPU durations must not be added.

`MSCCLPP_BUILD_DOCA_STOCK_FOLLOWUPS=ON` adds three more independent targets:
`mp_unit_doca_stock_cqfast_tests`, `mp_unit_doca_stock_bf_overlap_tests` and
`mp_unit_doca_stock_wqe_template_tests`. The CQ variant caches immutable queue
metadata and exclusive-owner progress, retaining system-scope acquire ordering,
receive opcode/sequence checks and error reporting. Hardware-visible objects
stay in their original memory. The BF variant delays its source-consumption
wait until after send-CQ polling, but `flush` completes both and a subsequent post
waits before reusing shared WQE storage. Its private pending state must not be
copied while a source transfer is outstanding. The template variant initializes
the fixed four-byte BF header on first use and patches the index, sequence and
payload thereafter; other sizes and regular doorbells use the original path.
Both posting variants retain the complete global SQ mirror and publication ordering.

## Requirements

- A Hopper or newer NVIDIA GPU and an RDMA NIC with a BlueFlame UAR
  (`DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF`). Device code must target `sm_90` or newer.
- RDMA atomics on both sides for `accumulate`; a GPUNetIO endpoint cannot connect to an endpoint in `HostNoAtomic`
  mode.
- The local endpoint must be on a GPU (`EndpointConfig::device.type == DeviceType::GPU`).

## Usage

Create the connection with `EndpointConfig::Ib::Mode::Device` and construct the `PortChannel` directly from the
semaphore and registered memories. This selects the Device backend; no `ProxyService` is needed:

```cpp
mscclpp::EndpointConfig cfg;
cfg.transport = mscclpp::Transport::RDMA0;
cfg.ib.mode = mscclpp::EndpointConfig::Ib::Mode::Device;
auto connection = communicator->connect(cfg, remoteRank).get();

auto localMem = communicator->registerMemory(buff, bytes, mscclpp::Transport::RDMA0);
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
