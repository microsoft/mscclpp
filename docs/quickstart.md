# Quick Start

(prerequisites)=
## Prerequisites

* GPUs
    * NVIDIA CUDA architecture 7.0 (Volta) or later, or AMD CDNA 2 architecture (GFX90a) or later are required. Features are more thoroughly tested on CUDA architecture 8.0 (Ampere) or later and AMD CDNA 3 architecture (GFX942) or later.
    * A part of the features require GPUs to be connected peer-to-peer (through NVLink/xGMI or under the same PCIe switch).
        * On NVIDIA platforms, check the connectivity via `nvidia-smi topo -m`. If the output shows `NV#` or `PIX`, it means the GPUs are connected peer-to-peer.
        * On AMD platforms, check the connectivity via `rocm-smi --showtopohops`. If the output shows `1`, it means the GPUs are connected peer-to-peer.
    * Below are example systems that meet the requirements:
        * Azure SKUs
            * [ND_A100_v4](https://learn.microsoft.com/en-us/azure/virtual-machines/nda100-v4-series)
            * [NDm_A100_v4](https://learn.microsoft.com/en-us/azure/virtual-machines/ndm-a100-v4-series)
            * [ND_H100_v5](https://learn.microsoft.com/en-us/azure/virtual-machines/nd-h100-v5-series)
        * Non-Azure Systems
            * NVIDIA A100 GPUs + CUDA >= 12.0
            * NVIDIA H100 GPUs + CUDA >= 12.0
            * AMD MI250X GPUs + ROCm >= 5.7
            * AMD MI300X GPUs + ROCm >= 6.0
* Toolchain
    * MSCCL++ is built as **C++20** (both host and device code), so a C++20-capable toolchain is required.
    * [CMake](https://cmake.org/) >= 3.25
    * A C++20-capable host compiler, e.g., GCC >= 11 or Clang >= 14
    * On NVIDIA platforms, **CUDA Toolkit >= 12.0** is required. `nvcc` first added `-std=c++20` support in CUDA 12.0, so earlier toolkits (11.x and below) cannot build the project.
* OS
    * Tested on Ubuntu 20.04 and later
* Libraries
    * [libnuma](https://github.com/numactl/numactl)
        ```bash
        sudo apt-get install libnuma-dev
        ```
    * (Optional, for [building the Python module](#install-from-source-python-module)) Python >= 3.10 and Python Development Package
        ```bash
        sudo apt-get satisfy "python3 (>=3.10), python3-dev (>=3.10)"
        ```
        If you don't want to build Python module, you need to set `-DMSCCLPP_BUILD_PYTHON_BINDINGS=OFF` in your `cmake` command (see details in [Install from Source](#install-from-source)).
    * (Optional, for benchmarks) MPI
    * (Optional, for NVIDIA platforms) [GDRCopy](https://github.com/NVIDIA/gdrcopy) >= 2.5.1
        * GDRCopy is required for IB `HostNoAtomic` mode, which uses CPU-side signal forwarding to GPU memory via BAR1 mappings. This mode is used on platforms where RDMA atomics are not available (e.g., when using Data Direct Virtual Functions).
        * Install GDRCopy from source or via packages. See the [GDRCopy installation guide](https://github.com/NVIDIA/gdrcopy#installation).
* Others
    * For RDMA (InfiniBand or RoCE) support on NVIDIA platforms, [GPUDirect RDMA](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-rdma.html#gpudirect-rdma-and-gpudirect-storage) should be supported by the system. See the detailed prerequisites from [this NVIDIA documentation](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-rdma.html#common-prerequisites).
    * For NVLink SHARP (NVLS) support on NVIDIA platforms, the Linux kernel version should be 5.6 or above.

(docker-images)=
## Docker Images

We provide docker images which package all prerequisites for MSCCL++. You can setup your dev environment with the following command. Note that our docker images don't contain MSCCL++ by default, so you need to build it from source inside the container (see [Install from Source](#install-from-source) below).

```bash
# For NVIDIA platforms
$ docker run -it --privileged --net=host --ipc=host --gpus all --name mscclpp-dev ghcr.io/microsoft/mscclpp/mscclpp:base-dev-cuda12.9 bash
# For AMD platforms
$ docker run -it --privileged --net=host --ipc=host --security-opt=seccomp=unconfined --group-add=video --name mscclpp-dev ghcr.io/microsoft/mscclpp/mscclpp:base-dev-rocm7.2 bash
```

See all available images [here](https://github.com/microsoft/mscclpp/pkgs/container/mscclpp%2Fmscclpp).

(install-from-source)=
## Install from Source

If you want to install only the Python module, you can skip this section and go to [Install from Source (Python Module)](#install-from-source-python-module).

CMake 3.25 or later is required.

```bash
$ git clone https://github.com/microsoft/mscclpp.git
$ mkdir -p mscclpp/build && cd mscclpp/build
```

For NVIDIA platforms, build MSCCL++ as follows. Replace `/usr` with your desired installation path.

```bash
# For NVIDIA platforms
$ cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr ..
$ make -j$(nproc)
```

For AMD platforms, we recommend using HIPCC instead of the default C++ compiler. The HIPCC path is usually `/opt/rocm/bin/hipcc` in official ROCm installations. If the path is different in your environment, please change it accordingly.

```bash
# For AMD platforms (recommended)
$ CXX=/opt/rocm/bin/hipcc cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr ..
$ make -j$(nproc)
```

If your build environment uses a non-Clang C++ compiler (such as `g++`), you can omit `CXX=/opt/rocm/bin/hipcc`: CMake compiles HIP sources using its `HIP` language support and links against `hip::host`. Code coverage (`-DMSCCLPP_ENABLE_COVERAGE=ON`) on ROCm still requires `hipcc` or Clang as the C++ compiler.

After build succeeds, install the headers and binaries.

```bash
$ sudo make install
```

```{tip}
There are a few optional CMake options you can set:
- `-DMSCCLPP_GPU_ARCHS=<arch-list>`: Specify the GPU architectures to build for. For example, `-DMSCCLPP_GPU_ARCHS="80,90"` for NVIDIA A100 and H100 GPUs, `-DMSCCLPP_GPU_ARCHS=gfx942` for AMD MI300x GPU.
- `-DMSCCLPP_BYPASS_GPU_CHECK=ON -DMSCCLPP_USE_CUDA=ON`: If the build environment doesn't have GPUs and only has CUDA installed, you can set these options to bypass GPU checks and use CUDA APIs. This is useful for building on CI systems or environments without GPUs.
- `-DMSCCLPP_BYPASS_GPU_CHECK=ON -DMSCCLPP_USE_ROCM=ON`: If the build environment doesn't have GPUs and only has ROCm installed, you can set these options to bypass GPU checks and use ROCm APIs.
- `-DMSCCLPP_USE_IB=OFF`: Don't build InfiniBand support.
- `-DMSCCLPP_BUILD_PYTHON_BINDINGS=OFF`: Don't build the Python module.
- `-DMSCCLPP_BUILD_TESTS=ON`: Build C++ unit tests and examples (default: `OFF`).
- `-DMSCCLPP_BUILD_EXT_NCCL=OFF`: Don't build the NCCL API.
```

(install-from-source-python-module)=
## Install from Source (Python Module)

Python 3.10 or later is required.

```bash
# For NVIDIA platforms (specify your CUDA version)
$ python -m pip install ".[cuda12]"
# For AMD platforms
$ CXX=/opt/rocm/bin/hipcc python -m pip install ".[rocm7]"
```

> **Note:** Select a platform extra (`cuda12`, `cuda13`, `rocm6`, or `rocm7`) to install the
> matching CUDA or HIP Python bindings. Running `pip install .` without an extra does not
> install these bindings. CuPy is not required.

Optional extras can be installed by specifying them in brackets. Available extras:
- **`cuda12`**, **`cuda13`**: Install CUDA Python bindings for your CUDA version.
- **`rocm6`**, **`rocm7`**: Install HIP Python for the matching AMD ROCm major version.
- **`ep`**: Install PyTorch (`torch>=2.1`) for the Expert-Parallel (`mscclpp.ep`) interface.
- **`benchmark`**: Install benchmark dependencies (mpi4py, prettytable, netifaces, matplotlib).
- **`test`**: Install test dependencies (pytest, mpi4py, netifaces). To run `python/test/test_mscclpp.py`, also pass `CMAKE_ARGS="-DMSCCLPP_BUILD_TESTS=ON"` during `pip install` to build the native test extension (default builds keep `MSCCLPP_BUILD_TESTS=OFF`).
- **`test-cuda12`**, **`test-cuda13`**: Include the shared `test` dependencies and CuPy for CUDA testing. Use alongside the matching platform extra and select only one CUDA version.
- **`test-rocm6`**, **`test-rocm7`**: Include the shared `test` dependencies and HIP-built CuPy for ROCm testing. Use alongside the matching platform extra. ROCm 6 uses CuPy 13.6.0; ROCm 7 uses CuPy 14.x. Set `CUPY_INSTALL_USE_HIP=1` and `ROCM_HOME` when building CuPy from source.

```bash
# Example: install with CUDA 12 and benchmark extras
$ python -m pip install ".[cuda12,benchmark]"
# Example: install with CuPy for testing and benchmarking on CUDA 12
$ CMAKE_ARGS="-DMSCCLPP_BUILD_TESTS=ON" python -m pip install ".[cuda12,benchmark,test-cuda12]"
# Example: install with CuPy for testing and benchmarking on ROCm 6 / MI300X
$ CMAKE_ARGS="-DMSCCLPP_BUILD_TESTS=ON" CUPY_INSTALL_USE_HIP=1 ROCM_HOME=/opt/rocm HCC_AMDGPU_TARGET=gfx942 CXX=/opt/rocm/bin/hipcc python -m pip install ".[rocm6,benchmark,test-rocm6]"
```

Production installs such as `.[cuda12]` and `.[rocm6]` do not require CuPy.
When CuPy is installed via a `test-cuda*` or `test-rocm*` extra, tests and
benchmark validation use CuPy array operations and zero-copy views on the
matching GPU backend (CUDA CuPy wheels cannot be used on ROCm). Installs without
CuPy validate with NumPy instead.

On ROCm, building CuPy from source requires `CUPY_INSTALL_USE_HIP=1`,
`ROCM_HOME`, and the target GPU architecture in `HCC_AMDGPU_TARGET`.

The NCCL comparison in `python -m mscclpp_benchmark.allreduce_bench` also requires
the vendor's NCCL (`libnccl.so.2`) or RCCL (`librccl.so.1`) system library.
Set `MSCCLPP_BENCH_NCCL_LIBRARY` to its absolute shared-library path if it is not
on the loader search path. Use the vendor library, not the MSCCL++ NCCL-compatible
shim, for a meaningful comparison.

(mrc-support)=
## MRC Support

MSCCL++ supports execution over **Multi-path Reliable Connection (MRC)**, which enables the use of multiple network paths to improve bandwidth utilization and resilience.

To enable MRC support, you must configure both the **build-time** and **runtime** environments as described below.

---

### 1. Install MRC Verbs Shim

MSCCL++ relies on a custom verbs shim library that intercepts standard `libibverbs` calls and redirects them to an MRC-enabled implementation.

- Install the [MRC verbs shim library](https://github.com/microsoft/mrc-verbs-shim-lib) on all nodes in the cluster.
- Ensure that the underlying system has MRC support enabled.

---

### 2. Build MSCCL++ with MRC Enabled

Enable MRC support during the build by adding the following CMake option:

```bash
-DMSCCLPP_USE_MRC=ON
```

This configures MSCCL++ to use the MRC-enabled verbs layer at runtime.

### 3. Configure Runtime Environment

At runtime, set `MRC_SHIM_HOME` to your MRC verbs shim install directory and pass these environment variables to override the default RDMA libraries:

```bash
-x MSCCLPP_IBV_SO=${MRC_SHIM_HOME}/libibverbs.so
-x LD_LIBRARY_PATH=${MRC_SHIM_HOME}/mrc-header-lib:$LD_LIBRARY_PATH
-x VMRC_LIBMRC_SO=/opt/mellanox/doca/lib/aarch64-linux-gnu/libnv_mrc.so
-x VMRC_LIBIBVERBS_SO=/lib/aarch64-linux-gnu/libibverbs.so.1
```

(vscode-dev-container)=
## VSCode Dev Container

If you are using VSCode, you can use our VSCode Dev Container that automatically launches a development environment and installs MSCCL++ in it. Steps to use our VSCode Dev Container:

1. Open the MSCCL++ repository in VSCode.
2. Make sure your Docker is running.
3. Make sure you have the [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers) installed in VSCode.
4. Open the command palette with `Ctrl`+`Shift`+`P` and select
   `Dev Containers: Rebuild and Reopen in Container`.
5. Wait for the container to build and open (may take a few minutes).

```{note}
- Our Dev Container is set up for NVIDIA GPUs by default. If you are using AMD GPUs, you need to copy [`devcontainer_amd.json`](https://github.com/microsoft/mscclpp/blob/main/.devcontainer/devcontainer_amd.json) to [`devcontainer.json`](https://github.com/microsoft/mscclpp/blob/main/.devcontainer/devcontainer.json).
- Our Dev Container runs an SSH server over the host network and the port number is `22345` by default. You can change the port number by modifying the `SSH_PORT` argument in the [`devcontainer.json`](https://github.com/microsoft/mscclpp/blob/main/.devcontainer/devcontainer.json) file.
- Our Dev Container uses a non-root user `devuser` by default, but note that you may need the root privileges to enable all hardware features of the GPUs inside the container. `devuser` is already configured to have `sudo` privileges without a password.
```

For more details on how to use the Dev Container, see the [Dev Containers tutorial](https://code.visualstudio.com/docs/devcontainers/tutorial).

## Unit Tests

Configure the build with `-DMSCCLPP_BUILD_TESTS=ON` first (`MSCCLPP_BUILD_TESTS` defaults to `OFF`).

`unit_tests` require one GPU on the system. It only tests operation of basic components.

```bash
$ make -j unit_tests
$ ./bin/unit_tests
```

For thorough testing of MSCCL++ features, we need to use `mp_unit_tests` that require at least two GPUs on the system. `mp_unit_tests` also requires MPI to be installed on the system. For example, the following commands compile and run `mp_unit_tests` with two processes (two GPUs). The number of GPUs can be changed by changing the number of processes.

```bash
$ make -j mp_unit_tests
$ mpirun -np 2 ./bin/mp_unit_tests
```

To run `mp_unit_tests` with more than two nodes, you need to specify the `-ip_port` argument that is accessible from all nodes. For example:

```bash
$ mpirun -np 16 -npernode 8 -hostfile hostfile ./bin/mp_unit_tests -ip_port 10.0.0.5:50000
```

## Performance Benchmark

### Python Benchmark and Tuning

[Install the MSCCL++ Python package](#install-from-source-python-module) and run the Python collective benchmark as follows. It requires MPI on the system.

```bash
# Install with benchmark dependencies and the appropriate CUDA/ROCm extras.
# Replace `cuda12` with your platform: cuda12, cuda13, rocm6, or rocm7.
$ python3 -m pip install ".[cuda12,benchmark,test]"

```

To autotune launch parameters and save a tuned config:

```bash
$ PYTHONPATH=$PWD/python mpirun -np 8 --allow-run-as-root \
    python3 -m mscclpp_benchmark.bench_collective \
    --collective allreduce \
    --dtype float16 \
    --batch-sizes 1,2,4,8 \
    --autotune \
    --write-config /tmp/mscclpp_tuned_configs.json
```

Use the tuned config in a benchmark:

```bash
$ PYTHONPATH=$PWD/python mpirun -np 8 --allow-run-as-root \
    python3 -m mscclpp_benchmark.bench_collective \
    --collective allreduce \
    --dtype float16 \
    --config-path /tmp/mscclpp_tuned_configs.json
```

(nccl-benchmark)=
### NCCL/RCCL Benchmark over MSCCL++

We implement [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api.html) APIs using MSCCL++. How to use:

1. [Build MSCCL++ from source](#install-from-source).
2. Replace your `libnccl.so` library with `libmscclpp_nccl.so`, which is compiled under `./build/lib/` directory.

For example, you can run [nccl-tests](https://github.com/NVIDIA/nccl-tests) using `libmscclpp_nccl.so` as follows, where `MSCCLPP_BUILD` is your MSCCL++ build directory.

```bash
mpirun -np 8 --bind-to numa --allow-run-as-root -x LD_PRELOAD=$MSCCLPP_BUILD/lib/libmscclpp_nccl.so ./build/all_reduce_perf -b 1K -e 256M -f 2 -d half -G 20 -w 10 -n 50
```

If MSCCL++ is built on AMD platforms, `libmscclpp_nccl.so` would replace the [RCCL](https://github.com/ROCm/rccl) library (i.e., `librccl.so`).

MSCCL++ also supports fallback to NCCL/RCCL collectives by setting the following environment variables.
```bash
-x MSCCLPP_NCCL_LIB_PATH=/path_to_nccl_lib/libnccl.so (or /path_to_rccl_lib/librccl.so for AMD platforms)
-x MSCCLPP_FORCE_NCCL_FALLBACK_OPERATION="list of collective name[s]"
```

When `MSCCLPP_NCCL_LIB_PATH` is set, MSCCL++ falls back automatically to NCCL/RCCL only when no native MSCCL++ algorithm handles a call. `MSCCLPP_FORCE_NCCL_FALLBACK_OPERATION` defaults to `""` (empty); set it to a comma-separated list of collectives (`"allgather"`, `"allreduce"`, `"broadcast"`, `"reducescatter"`) or `"all"` to force fallback for those collectives.

Example 1, Allreduce will fallback to NCCL ncclAllReduce since allreduce is in the fallback list.
```bash
mpirun -np 8 --bind-to numa --allow-run-as-root -x LD_PRELOAD=$MSCCLPP_BUILD/lib/libmscclpp_nccl.so -x MSCCLPP_NCCL_LIB_PATH=$NCCL_BUILD/lib/libnccl.so -x MSCCLPP_FORCE_NCCL_FALLBACK_OPERATION="allreduce,allgather" ./build/all_reduce_perf -b 1K -e 256M -f 2 -d half -G 20 -w 10 -n 50
```

Example 2, ReduceScatter will still use msccl++ implementation since reducescatter is not in the fallback list.
```bash
mpirun -np 8 --bind-to numa --allow-run-as-root -x LD_PRELOAD=$MSCCLPP_BUILD/lib/libmscclpp_nccl.so -x MSCCLPP_NCCL_LIB_PATH=$NCCL_BUILD/lib/libnccl.so -x MSCCLPP_FORCE_NCCL_FALLBACK_OPERATION="broadcast" ./build/reduce_scatter_perf -b 1K -e 256M -f 2 -d half -G 20 -w 10 -n 50
```

On AMD platforms, you need to add `RCCL_MSCCL_ENABLE=0` to avoid conflicts with the fallback features.

**NOTE:** We also provide an NCCL audit shim library that can be used as a drop-in replacement for `libnccl.so` without modifying the original application. Set `LD_PRELOAD` as a global environment variable will cause applications to load cuda libraries from the host system, which may lead to errors in some environments (such as building pipeline in the CPU machine). To avoid this, you can use the audit shim library instead of setting `LD_PRELOAD` directly.
```bash
export LD_AUDIT=$MSCCLPP_INSTALL_DIR/libmscclpp_audit_nccl.so
export LD_LIBRARY_PATH=$MSCCLPP_INSTALL_DIR:$LD_LIBRARY_PATH
torchrun --nnodes=1 --nproc_per_node=8 your_script.py
```

## Version Tracking

The MSCCL++ Python package includes comprehensive version tracking that captures git repository information at build time. This feature allows users to identify the exact source code version of their installed package.

### Version Format

The package version includes the git commit hash directly in the version string for development builds:
- **Release version**: `0.7.0`
- **Development version**: `mscclpp-0.8.0.post1.dev0+gc632fee37.d20251007`

### Checking Version Information

After installation, you can check the version information in several ways:

**From Python:**
```python
import mscclpp

# Access individual attributes
print(f"Version: {mscclpp.__version__}")           # Full version with commit
Version: 0.8.0.post1.dev0+gc632fee37.d20251007

# Get as dictionary
mscclpp.version
{'version': '0.8.0.post1.dev0+gc632fee37.d20251007', 'git_commit': 'g50382c567'}
```
