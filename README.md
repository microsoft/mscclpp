# MSCCL++

[![Latest Release](https://img.shields.io/github/release/microsoft/mscclpp.svg)](https://github.com/microsoft/mscclpp/releases/latest)
[![License](https://img.shields.io/github/license/microsoft/mscclpp.svg)](LICENSE)
[![CodeQL](https://github.com/microsoft/mscclpp/actions/workflows/codeql-analysis.yml/badge.svg?branch=main)](https://github.com/microsoft/mscclpp/actions/workflows/codeql-analysis.yml)
[![Docs Build](https://github.com/microsoft/mscclpp/actions/workflows/doc-build.yml/badge.svg)](https://microsoft.github.io/mscclpp/)
[![codecov](https://codecov.io/gh/microsoft/mscclpp/graph/badge.svg?token=DAV9DGHAY2)](https://codecov.io/gh/microsoft/mscclpp)

| Testing Pipelines        | Build Status      |
|--------------------------|-------------------|
| Unit Tests (CUDA)        | [![Build Status](https://msazure.visualstudio.com/One/_apis/build/status%2FCustom%2FMSCCLPP%2Fmscclpp-ut?branchName=main&jobName=UnitTestH100)](https://msazure.visualstudio.com/One/_build/latest?definitionId=398325&branchName=main) |
| Unit Tests (ROCm)        | [![Build Status](https://msazure.visualstudio.com/One/_apis/build/status%2FCustom%2FMSCCLPP%2Fmscclpp-ut?branchName=main&jobName=UnitTestMI300X)](https://msazure.visualstudio.com/One/_build/latest?definitionId=398325&branchName=main) |
| Integration Tests (CUDA) | [![Build Status](https://msazure.visualstudio.com/One/_apis/build/status%2FCustom%2FMSCCLPP%2Fmscclpp-test?branchName=main&jobName=Integration%20test%20H100)](https://msazure.visualstudio.com/One/_build/latest?definitionId=398479&branchName=main) |
| NCCL Tests               | [![Build Status](https://msazure.visualstudio.com/One/_apis/build/status%2FCustom%2FMSCCLPP%2Fmscclpp-nccl?repoName=microsoft%2Fmscclpp&branchName=main&jobName=Run%20MSCCLPP%20over%20NCCL%20Test%20(H100))](https://msazure.visualstudio.com/One/_build/latest?definitionId=320665&repoName=microsoft%2Fmscclpp&branchName=main) |
| RCCL Tests               | [![Build Status](https://msazure.visualstudio.com/One/_apis/build/status%2FCustom%2FMSCCLPP%2Fmscclpp-rccl?branchName=main&jobName=Run%20MSCCLPP%20over%20RCCL%20Test%20(MI300X))](https://msazure.visualstudio.com/One/_build/latest?definitionId=448013&branchName=main) |

A GPU-driven communication stack for scalable AI inference and distributed GPU applications.

| [Quick Start](https://microsoft.github.io/mscclpp/quickstart.html)
| [Tutorials](https://microsoft.github.io/mscclpp/tutorials.html)
| [API Reference](https://microsoft.github.io/mscclpp/cpp_api.html)
| [Paper](https://doi.org/10.1145/3779212.3790188)
|

## Overview

MSCCL++ exposes lightweight, GPU-driven inter-GPU communication abstractions across CUDA, HIP, C++, and Python. Instead of treating communication as a black-box host call, MSCCL++ lets applications overlap communication directly with compute and tailor collectives to workload-specific traffic patterns.

<p align="center">
  <img src="./docs/figs/abstractions.png" alt="MSCCL++ Abstractions" width="800"/>
</p>

- **Device-initiated, one-sided, zero-copy primitives:** Issue `put`, `get`, `accumulate`, `signal`, `flush`, and `wait` directly from GPU kernels over user buffers without requiring matching receive calls on peer GPUs.
- **Unified channels across links:** Write against one consistent device model across intra-node NVLink/xGMI and inter-node InfiniBand/RoCE using [`MemoryChannel`](./include/mscclpp/memory_channel_device.hpp) (direct peer memory access), [`PortChannel`](./include/mscclpp/port_channel_device.hpp) (host proxy or [GPUNetIO](./docs/guide/gpunetio.md) device-initiated RDMA), and [`SwitchChannel`](./include/mscclpp/switch_channel_device.hpp) (NVLink SHARP multicast and in-network reduction).
- **Multiple entry points:** Use the drop-in NCCL/RCCL API shim, author custom collectives in Python with the MSCCL++ DSL, run native Expert-Parallel (`mscclpp.ep`) dispatch/combine for MoE models, or program CUDA/HIP device handles directly.

## Getting Started

Install the Python package with your platform extra (`cuda12`, `cuda13`, `rocm6`, or `rocm7`; add `ep` or `moe-benchmark` as needed), or build the C++ libraries from source following [Quick Start](./docs/quickstart.md):

```bash
python3 -m pip install ".[cuda12]"
```

| Goal | Start here |
| --- | --- |
| Build from source or run the drop-in NCCL/RCCL shim | [Quick Start](./docs/quickstart.md) |
| Write custom collectives in Python (DSL) or integrate with PyTorch | [DSL Quick Start](./docs/dsl/quick_start.md) · [PyTorch Integration](./docs/guide/mscclpp-torch-integration.md) |
| Run or benchmark MoE Expert Parallelism (EP) | [`mscclpp.ep` Guide](./python/mscclpp/ep/README.md) · [Unified MoE/EP Benchmark](./python/mscclpp_benchmark/moe_bench/README.md) |
| Program channels directly in CUDA/HIP or Python | [Tutorials](./docs/tutorials.rst) · [GPUNetIO Guide](./docs/guide/gpunetio.md) · [SwitchChannel Example](./examples/tutorials/05-switch-channel) |

## Minimal Device Example

Channels are initialized on the host and copied to the GPU as lightweight device handles. A single GPU thread can issue one-sided transfers and synchronize directly with a peer GPU:

```cpp
__device__ mscclpp::PortChannelDeviceHandle<mscclpp::PortChannelBackend::Host> channel;

__global__ void sendAndSync() {
  if (threadIdx.x == 0) {
    channel.put(/*dstOffset=*/0, /*srcOffset=*/0, /*size=*/1024);
    channel.signal();
    channel.wait();
  }
}
```

See the [Tutorials](./docs/tutorials.rst) for complete host setup (`TcpBootstrap`, `Communicator`, `ProxyService`), `MemoryChannel`, `SwitchChannel`, and custom proxy examples.

## Contributing

This project welcomes contributions and suggestions. Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit https://cla.opensource.microsoft.com.

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.

## Citation

If you use this project for your work, please cite our [ASPLOS '26 paper](https://doi.org/10.1145/3779212.3790188):

```bibtex
@inproceedings{hwang2026mscclpp,
  author    = {Hwang, Changho and Cheng, Peng and Dathathri, Roshan and Jangda, Abhinav and Maleki, Saeed and Musuvathi, Madan and Saarikivi, Olli and Shah, Aashaka and Yang, Ziyue and Li, Binyang and Rocha, Caio and Zhou, Qinghua and Ghazimirsaeed, Mahdieh and Anantharamu, Sreevatsa and Jose, Jithin},
  title     = {MSCCL++: Rethinking GPU Communication Abstractions for AI Inference},
  booktitle = {Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS '26)},
  year      = {2026},
  pages     = {1201--1215},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3779212.3790188}
}
```
