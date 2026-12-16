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

Each notification validates the receive opcode and sequence number, including wrap: general commands and
acknowledgments validate the low 30 bits, while ordinary notifications and compact accumulations reserve bit 29 as a
no-payload flag and validate the low 29 bits. The top two immediate bits distinguish ordinary notifications,
general/compact accumulation and acknowledgments.
Send completion, BlueFlame shared-source lifetime, receive credits and error/timeout checks remain enforced in Release.
`ReceiveVisibility::Explicit` defaults to a one-byte DUMP on a separate self-connected QP before publishing receive completion.
`ReceiveVisibility::Implicit` selects hardware/allocation-qualified visibility; a receive CQ alone is
not a general payload-publication guarantee. Qualify correctness and stress on the actual allocation and hardware
before using Implicit visibility. There is no guarantee that standalone prototype latency survives integration.

`accumulate(offset, delta)` and `putWithAccumulate(dstOffset, srcOffset, bytes, accOffset, delta)` support
aligned 64-bit destination words with signed modulo-2^64 addition. General updates send a 28-byte inline wire command
to a 64-slot registered mailbox ring; the receiving GPU validates its sequence, address, key and logical registration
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

An accumulation may return before peer application. When the 64-slot command credit window is full, posting waits for
peer application acknowledgments while progressing incoming receives; both peers must remain able to progress. `flush()` and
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
immediately, isolating acknowledgment scheduling. General updates use a 28-byte inline wire command into the 64-slot
mailbox ring plus acknowledgment and metadata DUMP; compact updates use an immediate plus acknowledgment. These
benchmarks do not characterize fan-in.

The `PingPongIbDeviceNoAtomic*` and `PingPongPerfIbDeviceNoAtomic*` tests run the unchanged stock GPU loop through
the real library. Additional tests cover byte transfers, signal-only operations, sequence wrap, duplicate bindings,
protocol rejection, and concurrent shared-consistency-QP waits.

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

### HybridPortChannel (LL16 + Bulk Coalesced Waves)

`HybridPortChannel` (`include/mscclpp/hybrid_port_channel.hpp`, `include/mscclpp/hybrid_port_channel_device.hpp`)
layers an automatic message-size router over `PortChannelBackend::DeviceNoAtomic`:

- Messages up to `thresholdBytes` route over a bounded `LL16Packet` ring buffer with in-band epoch flags and
  credit-based flow control, eliminating receive-side `DUMP` overhead for small messages.
- Messages larger than `thresholdBytes` route over the zero-copy `DeviceNoAtomic` bulk `WRITE_WITH_IMM` path.
- Multi-peer collective waves (`hybridAlltoAllWaveBlock`, `hybridAlltoAllUniformWaveBlock`, and
  `completeMultiQpReceiveVisibilityBlock`) coalesce explicit receive-visibility `DUMP` operations to one `DUMP`
  per distinct NIC consistency domain across the wave, instead of one `DUMP` per peer.

Configure the default aggregate/group LL16 routing threshold with `MSCCLPP_GPUNETIO_LL16_THRESHOLD` (in bytes):

- Unset or `< 0`: uses the built-in heuristic (`defaultLl16Threshold(numQps)`: 32 KiB for 1 QP or 16 KiB aggregate
  for multi-QP groups; `defaultPerQpLl16Threshold(numQps)` divides this evenly across `numQps`).
- `0`: disables LL16 routing and forces the zero-copy bulk path for all sizes.
- `> 0`: overrides the aggregate/group threshold (`defaultLl16Threshold(numQps)`) to the specified byte size
  (`defaultPerQpLl16Threshold(numQps)` divides it evenly across `numQps`).

## Requirements

- A Hopper or newer NVIDIA GPU and an RDMA NIC with a BlueFlame UAR
  (`DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF`). Device code must target `sm_90` or newer.
- For `EndpointConfig::Ib::Mode::Device`, RDMA atomics are required on both sides (including for `accumulate`); a
  `Mode::Device` endpoint cannot connect to an endpoint in `HostNoAtomic` mode. `EndpointConfig::Ib::Mode::DeviceNoAtomic`
  (when built with `MSCCLPP_GPUNETIO_SDK=ON`) does not require NIC RDMA atomics, but requires mlx5 Data Direct and
  CUDA >= 12.8.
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
