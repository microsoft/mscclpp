# Native MRC

Build with `MSCCLPP_USE_MRC=ON` as described in the [quickstart](../quickstart.md#mrc-support).
Choose the protocol on each endpoint. `RDMA0`-`RDMA7` select devices, and
`config.rdma.protocol` selects IB (default) or native MRC. Both peers must use the
same protocol, but their device indices can differ. A single communicator can
use both protocols on the same device, including for buffers registered before
either endpoint is created.

In C++ and Python, `config.ib` remains an alias for `config.rdma`. Changes through
either name affect the same options. Python also accepts the legacy `ib=` keyword
in place of `rdma=`.

```cpp
mscclpp::Communicator comm(bootstrap);
auto memory = comm.registerMemory(buffer, bytes, mscclpp::Transport::RDMA0);
mscclpp::EndpointConfig config(mscclpp::Transport::RDMA0);
config.rdma.protocol = mscclpp::RdmaProtocol::MRC;
config.mrc.qpHintEnable = true;
config.mrc.ccInitRate = 1048576;
config.mrc.ccMinRate = 65536;
config.mrc.ccMaxRate = 1048576;
auto connection = comm.connect(config, peer).get();
```

```python
import mscclpp

group = mscclpp.CommGroup(mpi_comm)
config = mscclpp.EndpointConfig(mscclpp.Transport.RDMA0)
config.rdma.protocol = mscclpp.RdmaProtocol.MRC
config.mrc = mscclpp.EndpointConfigMrc(
    qp_hint_enable=True, cc_init_rate=1048576, cc_min_rate=65536, cc_max_rate=1048576
)
connections = group.make_connection([peer], config)
```

Native MRC supports host-initiated writes and semaphore notifications using
write-with-immediate. A connection supports one active semaphore. CUDA GPU tokens
require GDRCopy; CPU tokens do not. Device mode, `accumulate`, and addressed
`updateAndSync` operations are not supported. IB requires RDMA atomics and never
switches to MRC automatically.

## Queue pair hints

Set `config.mrc` before creating the endpoint. Hints apply to that endpoint's
queue pair (QP) only. The peer does not inherit them, and IB ignores them.

| C++ field / Python field | Default | Meaning |
|---|---:|---|
| `qpHintEnable` / `qp_hint_enable` | `false` | Attach a hint during QP initialization. When disabled, rates are ignored. |
| `ccInitRate` / `cc_init_rate` | `0` | Initial congestion-control rate per QP. |
| `ccMinRate` / `cc_min_rate` | `0` | Connection-wide minimum divided by the QP count with integer truncation. |
| `ccMaxRate` / `cc_max_rate` | `0` | Maximum rate per QP. |

Rates are nonnegative decimal integers in provider-specific units, **not bits
per second**. Effective per-QP values must fit `uint32_t`; the provider may
impose tighter limits. NVIDIA's line-rate encoding is 1048576.

Each connection currently owns one QP and advertises one sending peer.
All-zero rates preserve provider defaults while still allowing a topology hint.
Invalid enabled rates or failures to create or attach a hint fail endpoint
creation rather than silently disabling it.