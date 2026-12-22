# RDMA providers

`RDMA0`-`RDMA7` identify devices, not protocols. Each endpoint selects IB
(default) or native MRC through `EndpointConfig::rdma.protocol`. A `Context`
caches one `VerbsProvider` per device slot. IB and MRC endpoints in that context
can use the same memory, even when it was registered before either endpoint.

## Resources and ownership

| Layer | Responsibility |
| --- | --- |
| `rdma_provider` | Resolve RDMA slots to providers and import metadata without opening a device. |
| `verbs` | Share device discovery, protection domains, registrations, QP setup, work requests, writes and completions. |
| `ib` | Use `ibv_*` QPs and completion queues. `IbConnection` uses RDMA atomics for signaling and accumulation. |
| `mrc` | Use `mrc_*` contexts, QPs and completion queues with verbs memory. `MrcConnection` forwards write-with-immediate notifications. |

```{mermaid}
flowchart LR
    C[Context] --> B["VerbsProvider : RdmaProvider"]
    E[Endpoint] --> Q["VerbsEndpoint&lt;Protocol&gt; : RdmaEndpoint"]
    R[RegisteredMemory] --> M["VerbsMemory : RdmaMemory"]
    Q -->|retain when local| B
    M -->|retain when local| B
    B --> D[VerbsDevice]
    D --> V[ibv_context]
    D --> PD[ibv_pd]
    D -->|MRC only| MC[mrc_context]
    Q --> QP["VerbsQp&lt;Protocol&gt;"]
    M --> MR[VerbsMr]
    Q -. IB .-> IB[IbConnection]
    Q -. MRC .-> MRC[MrcConnection]
```

Each provider owns one `VerbsDevice` for its RDMA slot. All queue pairs (QPs) and memory
registrations on that slot share the verbs context and protection domain (PD).
IB uses the verbs context directly. The first native MRC endpoint creates an
additional `mrc_context` and reuses it for subsequent MRC QPs, completion queues and hints.

Solid arrows denote ownership. Endpoints and registrations can exist without a
`Connection` and outlive their `Context`, so local wrappers retain their provider.
QP/MR destruction precedes provider release, keeping the device and PD alive.
Imported wrappers own metadata only and require no local NIC. Providers do not
own wrappers, avoiding ownership cycles. User backing buffers are not owned.

## Metadata and dispatch

`AllRDMATransports` covers the eight slots. The `IB0`-`IB7` names remain
compatibility aliases in C++ and Python. Transport tags and the 11-bit flag
layout are unchanged. Peers can use different device indices but must agree
on the protocol, even if they name the same device slot.

Endpoint metadata keeps the original IB layout. The byte after the QP metadata
identifies atomic IB (0) or native MRC (2). The retired non-atomic IB encoding
(1) is rejected. Local MRC hints are never sent to the peer. Memory records
retain the original verbs encoding and contain no protocol tag.

Registered-memory records contain a transport tag, IPC metadata and an owning
`RdmaMemory` pointer, with no IB fields or header dependency. Generic serialization
uses `detail::serialize` overloads that dispatch to the resource's virtual
`serialize()` method; the verbs implementation uses the same helpers on its
concrete wire values. `detail::deserialize` overloads select the provider and
return the advanced iterator. Raw-byte templates require trivially copyable
types, preventing accidental serialization of polymorphic resources or owning
pointers.

Per-record ownership preserves imported duplicate transports and their order.
Imports preserve metadata bytes, including padding, and work without local
protocol support. A `VerbsMemory` registration permits writes, plus remote reads
and atomics if the device supports them. IB endpoints require atomics; MRC QPs
only grant remote write access, even on devices that support both protocols.

## Connection data path

The diagram shows host mode. IB Device mode creates `GpuNetIoConnection` through
the same endpoint factory, but GPU PortChannel operations bypass the FIFO/proxy.
GPUNetIO accesses endpoint and MR wrappers using the same provider-owned `VerbsDevice`
and PD; its QP is released before the endpoint releases the provider.

```{mermaid}
flowchart LR
    G[GPU kernel] --> F["PortChannel / FIFO"]
    F --> P[ProxyService]
    P --> C[Connection]
    C --> I[IbConnection]
    I --> Q[IbQp]
    C --> M[MrcConnection]
    M --> MQ[MrcQp]
```

`VerbsConnection<Protocol>` transitions the QP and implements writes and flushes.
Only IB allocates a fetch-and-add result buffer. Only MRC preposts receives and
starts a forwarding thread when a semaphore attaches. MRC QP hints are configured
per endpoint; see [Native MRC](../guide/mrc.md).
