# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gc
import os
import time
import threading
import weakref

import numpy as np
import netifaces as ni
import pytest

from mscclpp import (
    ErrorCode,
    DataType,
    EndpointConfig,
    ExecutionPlan,
    Executor,
    Fifo,
    Host2DeviceSemaphore,
    Host2HostSemaphore,
    ProxyService,
    MemoryDevice2DeviceSemaphore,
    PortDevice2DeviceSemaphore,
    PortChannel,
    IbMode,
    ReceiveVisibility,
    TcpBootstrap,
    Transport,
    is_nvls_supported,
    is_bulk_supported,
    npkit,
    env,
    Device,
    DeviceType,
)
from mscclpp import CommGroup, GpuBuffer
from mscclpp_benchmark.arrays import array_module, to_array, to_buffer, copy_to
from mscclpp._mscclpp import is_hip
from mscclpp.utils import Kernel, KernelBuilder, pack
from mscclpp.gpu import (
    create_stream,
    device_synchronize,
    runtime_name,
    stream_destroy,
    stream_synchronize,
)
from ._cpp import _ext
from .mscclpp_mpi import MpiGroup, parametrize_mpi_groups, mpi_group

ethernet_interface_name = "eth0"


@parametrize_mpi_groups(1)
def test_gpu_backend(mpi_group: MpiGroup):
    assert isinstance(is_hip, bool)
    assert is_hip == (runtime_name() == "hip")
    assert Kernel.CU_LAUNCH_PARAM_END == (0x03 if is_hip else 0x00)


@parametrize_mpi_groups(1)
def test_gpu_buffer_external_view(mpi_group: MpiGroup):
    expected = np.arange(8, dtype=np.uint32)
    original = GpuBuffer.from_numpy(expected)
    wrapped = GpuBuffer.from_ptr(original.ptr, original.nbytes, original, dtype=original.dtype)
    assert wrapped.ptr == original.ptr
    assert wrapped.device_id == original.device_id
    np.testing.assert_array_equal(wrapped.to_numpy(), expected)
    view = wrapped[2:4]
    view.copy_from_numpy(np.full(view.shape, 19, dtype=np.uint32))
    expected[2:4] = 19
    np.testing.assert_array_equal(original.to_numpy(), expected)
    del original, wrapped
    np.testing.assert_array_equal(view.to_numpy(), expected[2:4])


@pytest.mark.parametrize(
    "dtype, storage",
    [
        (DataType.int32, np.int32),
        (DataType.uint32, np.uint32),
        (DataType.float16, np.float16),
        (DataType.float32, np.float32),
        (DataType.bfloat16, np.uint16),
        (DataType.float8_e4m3fn, np.uint8),
        (DataType.float8_e4m3fnuz, np.uint8),
        (DataType.float8_e5m2, np.uint8),
        (DataType.float8_e5m2fnuz, np.uint8),
        (DataType.uint8, np.uint8),
        (DataType.float8_e4m3b15, np.uint8),
    ],
)
def test_gpu_buffer_native_dtype_layout(dtype, storage):
    assert dtype.name == dtype.__name__
    with pytest.raises(AttributeError):
        dtype.name = "float64"
    buffer = GpuBuffer.from_ptr(0, 0, object(), dtype=dtype)
    assert buffer.dtype == dtype
    assert buffer.itemsize == np.dtype(storage).itemsize
    assert buffer.shape == (0,)
    assert buffer.nbytes == 0


@parametrize_mpi_groups(1)
@pytest.mark.parametrize("shape, order", [((2, 3), "C"), ((2, 3), "F"), ((), "C"), ((0, 3), "C")])
@pytest.mark.parametrize(
    "dtype",
    [
        np.float16,
        np.float32,
        np.int32,
        np.uint8,
        np.uint32,
    ],
)
def test_gpu_buffer_to_torch(mpi_group: MpiGroup, shape, order, dtype):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, np.dtype(dtype).name):
        pytest.skip("This PyTorch version does not support the dtype")
    buffer = GpuBuffer(shape, dtype=dtype, order=order)
    expected = np.ones(shape, dtype=dtype, order=order)
    buffer.copy_from_numpy(expected)
    tensor = buffer.to_torch()
    assert tuple(tensor.shape) == shape
    assert tensor.dtype == getattr(torch, np.dtype(dtype).name)
    assert tensor.device.index == buffer.device_id
    if buffer.size:
        assert tensor.data_ptr() == buffer.ptr
        assert tensor.stride() == tuple(s // buffer.itemsize for s in buffer.strides)
    np.testing.assert_array_equal(tensor.cpu().numpy(), expected)
    with torch.cuda.device(tensor.device):
        tensor.zero_()
        torch.cuda.synchronize()
    np.testing.assert_array_equal(buffer.to_numpy(), np.zeros(shape, dtype=dtype))
    del buffer
    gc.collect()
    np.testing.assert_array_equal(tensor.cpu().numpy(), np.zeros(shape, dtype=dtype))


@parametrize_mpi_groups(1)
@pytest.mark.parametrize(
    "dtype",
    [
        DataType.bfloat16,
        DataType.float8_e4m3fn,
        DataType.float8_e4m3fnuz,
        DataType.float8_e5m2,
        DataType.float8_e5m2fnuz,
    ],
)
def test_gpu_buffer_low_precision_to_torch(mpi_group: MpiGroup, dtype):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, dtype.name):
        pytest.skip("This PyTorch version does not support the dtype")
    bits = np.array([0, 1, 0x7F, 0xFF], dtype=np.uint16 if dtype == DataType.bfloat16 else np.uint8)
    buffer = GpuBuffer.from_numpy(bits, dtype=dtype)
    tensor = buffer.to_torch()
    assert buffer.dtype == dtype
    assert tensor.dtype == getattr(torch, dtype.name)
    assert tensor.data_ptr() == buffer.ptr
    np.testing.assert_array_equal(buffer.to_numpy(), bits)
    raw_dtype = torch.int16 if dtype == DataType.bfloat16 else torch.uint8
    expected = bits.view(np.int16) if dtype == DataType.bfloat16 else bits
    np.testing.assert_array_equal(tensor.view(raw_dtype).cpu().numpy(), expected)


@parametrize_mpi_groups(1)
def test_gpu_buffer_copies_follow_current_torch_stream(mpi_group: MpiGroup):
    torch = pytest.importorskip("torch")
    buffer = GpuBuffer(8, np.float32)
    stream = torch.cuda.Stream(device=buffer.device_id)
    expected = np.arange(8, dtype=np.float32)
    tensor = buffer.to_torch()
    with torch.cuda.stream(stream):
        buffer.copy_from_numpy(expected)
        tensor.add_(10)
        np.testing.assert_array_equal(buffer.to_numpy(), expected + 10)


@parametrize_mpi_groups(1)
def test_gpu_buffer_to_torch_null_backed_empty_storage(mpi_group: MpiGroup):
    torch = pytest.importorskip("torch")
    buffer = GpuBuffer.from_ptr(0, 0, object())
    tensor = buffer.to_torch()
    assert tuple(tensor.shape) == (0,)
    assert tensor.dtype == torch.uint8
    assert tensor.device.type == "cuda"
    assert tensor.device.index == torch.cuda.current_device() == buffer.device_id
    assert buffer.ptr == 0
    del buffer
    gc.collect()
    assert tensor.numel() == 0


@parametrize_mpi_groups(1)
def test_gpu_buffer_to_torch_retains_external_owner_and_slice(mpi_group: MpiGroup):
    torch = pytest.importorskip("torch")
    original = GpuBuffer.from_numpy(np.arange(8, dtype=np.float32))
    owner = weakref.ref(original)
    wrapped = GpuBuffer.from_ptr(original.ptr, original.nbytes, original, original.dtype)
    view = wrapped[1:7][2:4]
    tensor = view.to_torch()
    second = view.to_torch()
    assert tensor.data_ptr() == second.data_ptr() == original.ptr + 3 * original.itemsize
    del original, wrapped, view
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(tensor.cpu().numpy(), [3, 4])
    with torch.cuda.device(tensor.device):
        tensor.fill_(19)
        torch.cuda.synchronize()
    np.testing.assert_array_equal(owner().to_numpy(), [0, 1, 2, 19, 19, 5, 6, 7])
    child = tensor[:1]
    del tensor, second
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(child.cpu().numpy(), [19])
    del child
    gc.collect()
    assert owner() is None


@parametrize_mpi_groups(1)
def test_gpu_buffer_unconsumed_dlpack_releases_owner(mpi_group: MpiGroup):
    from mscclpp._mscclpp import cpp_gpu_buffer_to_dlpack

    buffer = GpuBuffer(4, np.float32)
    owner = weakref.ref(buffer)
    capsule = cpp_gpu_buffer_to_dlpack(buffer.ptr, "torch.float32", [4], [1], buffer.device_id, buffer)
    del buffer
    gc.collect()
    assert owner() is not None
    del capsule
    gc.collect()
    assert owner() is None


@parametrize_mpi_groups(1)
def test_flag_buffer_wraps_native_storage(mpi_group: MpiGroup):
    from mscclpp._core.algorithm import get_flag_buffer
    from mscclpp._mscclpp import cpp_get_flag_buffer

    ptr, nbytes, owner = cpp_get_flag_buffer()
    flags = get_flag_buffer()
    assert isinstance(flags, GpuBuffer)
    assert flags is get_flag_buffer()
    assert (flags.data.ptr, flags.nbytes) == (ptr, nbytes)
    assert flags.dtype == DataType.uint32
    native_view = GpuBuffer.from_ptr(ptr, nbytes, owner, dtype=np.uint32)
    np.testing.assert_array_equal(flags.to_numpy(), native_view.to_numpy())


@parametrize_mpi_groups(1)
def test_env(mpi_group: MpiGroup):
    e = env()
    assert isinstance(e.debug, str)
    with pytest.raises(AttributeError):
        # all attributes should be read-only
        e.debug = "INFO"

    # should be the same object
    e2 = env()
    assert e == e2


def all_ranks_on_the_same_node(mpi_group: MpiGroup):
    if (ethernet_interface_name in ni.interfaces()) is False:
        pytest.skip(f"{ethernet_interface_name} is not an interface to use on this node")
    my_ip = ni.ifaddresses(ethernet_interface_name)[ni.AF_INET][0]["addr"]
    root_ip = mpi_group.comm.bcast(my_ip, 0)
    last_rank_ip = mpi_group.comm.bcast(my_ip, mpi_group.comm.size - 1)
    return last_rank_ip == root_ip


@parametrize_mpi_groups(2, 4, 8, 16)
@pytest.mark.parametrize("ifIpPortTrio", [f"{ethernet_interface_name}:localhost:50000", ethernet_interface_name, ""])
def test_group_with_ip(mpi_group: MpiGroup, ifIpPortTrio: str):
    if (ethernet_interface_name in ni.interfaces()) is False:
        pytest.skip(f"{ethernet_interface_name} is not an interface to use on this node")
    my_ip = ni.ifaddresses(ethernet_interface_name)[ni.AF_INET][0]["addr"]
    root_ip = mpi_group.comm.bcast(my_ip, 0)
    if ifIpPortTrio == ethernet_interface_name:
        ifIpPortTrio += ":" + root_ip + ":50000"  # some random port

    if all_ranks_on_the_same_node(mpi_group) is False and "localhost" in ifIpPortTrio:
        # ranks are on different nodes
        pytest.skip("this case is not supported as localhost will be different for different nodes")

    group = CommGroup(mpi_group.comm, ifIpPortTrio)

    nelem = 1024
    memory = np.zeros(nelem, dtype=np.int32)
    nelemPerRank = nelem // group.nranks
    memory[(nelemPerRank * group.my_rank) : (nelemPerRank * (group.my_rank + 1))] = group.my_rank + 1
    memory_expected = np.zeros_like(memory)
    for rank in range(group.nranks):
        memory_expected[(nelemPerRank * rank) : (nelemPerRank * (rank + 1))] = rank + 1

    for rank in range(group.nranks):
        if rank == group.my_rank:
            continue
        group.send(memory[(nelemPerRank * group.my_rank) : (nelemPerRank * (group.my_rank + 1))], rank, 0)
    for rank in range(group.nranks):
        if rank == group.my_rank:
            continue
        group.recv(memory[(nelemPerRank * rank) : (nelemPerRank * (rank + 1))], rank, 0)

    assert np.array_equal(memory, memory_expected)


@parametrize_mpi_groups(2, 4, 8, 16)
def test_bootstrap_init_gil_release(mpi_group: MpiGroup):
    bootstrap = TcpBootstrap.create(mpi_group.comm.rank, mpi_group.comm.size)
    uniq_id = None
    if mpi_group.comm.rank == 0:
        # similar to NCCL's unique id
        uniq_id = bootstrap.create_unique_id()
    uniq_id_global = mpi_group.comm.bcast(uniq_id, 0)

    if mpi_group.comm.rank == 0:
        # rank 0 never initializes the bootstrap, making other ranks block
        pass
    else:
        check_list = []

        def check_target():
            check_list.append("this thread could run.")

        def init_target():
            try:
                # expected to raise a timeout after 3 seconds
                bootstrap.initialize(uniq_id_global, 3)
            except:
                pass

        init_thread = threading.Thread(target=init_target)
        check_thread = threading.Thread(target=check_target)
        init_thread.start()

        time.sleep(0.1)

        # check that the check thread is not blocked
        s = time.time()
        check_thread.start()
        check_thread.join()
        e = time.time()
        assert e - s < 0.1
        assert len(check_list) == 1

        init_thread.join()

    mpi_group.comm.barrier()


def create_connection(group: CommGroup, connection_type: str):
    if connection_type == "NVLS":
        all_ranks = list(range(group.nranks))
        tran = Transport.CudaIpc
        connection = group.make_connection(all_ranks, tran, use_switch=True)
        return connection

    remote_nghrs = list(range(group.nranks))
    remote_nghrs.remove(group.my_rank)
    if connection_type == "NVLink":
        tran = Transport.CudaIpc
    elif connection_type == "IB":
        tran = group.my_ib_device(group.my_rank % 8)
    else:
        assert False
    connections = group.make_connection(remote_nghrs, tran)
    return connections


def create_group_and_connection(mpi_group: MpiGroup, connection_type: str):
    if (connection_type == "NVLink" or connection_type == "NVLS") and all_ranks_on_the_same_node(mpi_group) is False:
        pytest.skip("cannot use nvlink/nvls for cross node")
    if connection_type == "IB" and os.environ.get("MSCCLPP_DISABLE_IB_TESTS", "0") != "0":
        pytest.skip("IB tests are disabled via MSCCLPP_DISABLE_IB_TESTS=1")
    group = CommGroup(mpi_group.comm)
    connection = create_connection(group, connection_type)
    return group, connection


@parametrize_mpi_groups(2, 4, 8, 16)
@pytest.mark.parametrize("transport", ["IB", "NVLink"])
def test_group_with_connections(mpi_group: MpiGroup, transport: str):
    create_group_and_connection(mpi_group, transport)


@parametrize_mpi_groups(1)
@pytest.mark.parametrize("nelem", [2**i for i in [0, 10, 15, 20]])
@pytest.mark.parametrize("dtype, expected_dtype", [(np.float32, DataType.float32), (np.float16, DataType.float16)])
def test_gpu_buffer(mpi_group: MpiGroup, nelem: int, dtype: np.dtype, expected_dtype: DataType):
    memory = GpuBuffer(nelem, dtype=dtype)
    assert memory.shape == (nelem,)
    assert memory.dtype == expected_dtype
    assert memory.itemsize == np.dtype(dtype).itemsize
    assert memory.nbytes == nelem * np.dtype(dtype).itemsize
    assert memory.data.ptr != 0
    assert memory.ptr != 0
    assert memory.allocation_size >= nelem * np.dtype(dtype).itemsize
    host = (np.arange(nelem) % 17).astype(dtype)
    memory.copy_from_numpy(host)
    np.testing.assert_array_equal(memory.to_numpy(), host)
    view = memory[: nelem // 2]
    view.copy_from_numpy(np.full(view.shape, 3, dtype=dtype))
    host[: nelem // 2] = 3
    np.testing.assert_array_equal(memory.to_numpy(), host)


@parametrize_mpi_groups(2, 4, 8, 16)
@pytest.mark.parametrize("connection_type", ["IB", "NVLink"])
@pytest.mark.parametrize("nelem", [2**i for i in [10, 15, 20]])
def test_connection_write(mpi_group: MpiGroup, connection_type: str, nelem: int):
    xp = array_module()
    group, connections = create_group_and_connection(mpi_group, connection_type)
    memory = GpuBuffer(nelem, dtype=np.int32)
    nelemPerRank = nelem // group.nranks
    sizePerRank = nelemPerRank * memory.itemsize
    view = memory[(nelemPerRank * group.my_rank) : (nelemPerRank * (group.my_rank + 1))]
    copy_to(view, xp.full(view.shape, group.my_rank + 1, dtype=np.int32))
    memory_expected = xp.zeros(memory.shape, dtype=np.int32)
    for rank in range(group.nranks):
        memory_expected[(nelemPerRank * rank) : (nelemPerRank * (rank + 1))] = rank + 1
    group.barrier()
    all_reg_memories = group.register_tensor_with_connections(memory, connections)
    for rank in connections:
        connections[rank].write(
            all_reg_memories[rank],
            sizePerRank * group.my_rank,
            all_reg_memories[group.my_rank],
            sizePerRank * group.my_rank,
            sizePerRank,
        )
    poll_for = 100
    for i in range(poll_for):
        all_correct = bool(xp.array_equal(to_array(memory), memory_expected))
        if all_correct:
            break
        time.sleep(0.1)
    for conn in connections:
        connections[conn].flush()
    device_synchronize()
    group.barrier()
    assert all_correct


@parametrize_mpi_groups(2, 4, 8, 16)
@pytest.mark.parametrize("connection_type", ["IB", "NVLink"])
@pytest.mark.parametrize("nelem", [2**i for i in [10, 15, 20, 27]])
@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_connection_write_and_signal(mpi_group: MpiGroup, connection_type: str, nelem: int, device: str):
    # this test starts with a random tensor on rank 0 and rotates it all the way through all ranks
    # and finally, comes back to rank 0 to make sure it matches all the original values

    if device == "cpu" and connection_type == "NVLink":
        pytest.skip("nvlink doesn't work with host allocated memory")
    xp = array_module() if device == "cuda" else np
    group, connections = create_group_and_connection(mpi_group, connection_type)
    if group.my_rank == 0:
        memory = xp.random.randn(nelem).astype(np.float32)
        memory_expected = memory.copy()
    else:
        memory = xp.zeros(nelem, dtype=np.float32)
    signal_memory = np.zeros(1, dtype=np.int64)
    if device == "cuda":
        memory = to_buffer(memory)
        signal_memory = GpuBuffer.from_numpy(signal_memory.view(np.uint8))

    all_reg_memories = group.register_tensor_with_connections(memory, connections)
    all_signal_memories = group.register_tensor_with_connections(signal_memory, connections)

    next_rank = (group.my_rank + 1) % group.nranks
    bufferSize = nelem * memory.itemsize
    dummy_memory_on_cpu = np.zeros(1, dtype=np.int64)

    signal_val = 123
    if group.my_rank != 0:
        while (signal_memory.to_numpy().view(np.int64)[0] if device == "cuda" else signal_memory[0]) != signal_val:
            time.sleep(0.1)
    connections[next_rank].write(all_reg_memories[next_rank], 0, all_reg_memories[group.my_rank], 0, bufferSize)
    connections[next_rank].flush()
    if group.my_rank == 0:
        if device == "cuda":
            copy_to(memory, xp.zeros(memory.shape, dtype=np.float32))
            device_synchronize()
        else:
            memory.fill(0)
    connections[next_rank].update_and_sync(
        all_signal_memories[next_rank], 0, dummy_memory_on_cpu.ctypes.data, signal_val
    )
    all_correct = False
    if group.my_rank == 0:
        while (signal_memory.to_numpy().view(np.int64)[0] if device == "cuda" else signal_memory[0]) != signal_val:
            time.sleep(0.1)
        all_correct = bool(xp.array_equal(to_array(memory) if device == "cuda" else memory, memory_expected))
    group.barrier()
    all_correct = mpi_group.comm.bcast(all_correct, 0)
    assert all_correct


def test_port_channel_binding_defaults():
    from mscclpp import _mscclpp as native

    host_base = native.CppBasePortChannelDeviceHandle()
    host_bound = native.CppPortChannelDeviceHandle()
    for handle in (host_base, host_bound):
        for name in ("semaphore_id_", "semaphore_", "fifo_", "raw"):
            assert hasattr(handle, name)
        assert isinstance(handle.raw, bytes)
        assert handle.semaphore_id_ == 0
    assert host_bound.src_ == host_bound.dst_ == 0
    for host_type, device_type in (
        (native.CppBasePortChannelDeviceHandle, native.CppBasePortChannelDeviceBackendHandle),
        (native.CppPortChannelDeviceHandle, native.CppPortChannelDeviceBackendHandle),
    ):
        assert host_type is not device_type
        handle = device_type()
        assert isinstance(handle.raw, bytes) and len(handle.raw) > 0
        assert not hasattr(handle, "semaphore_id_")
    assert isinstance(PortDevice2DeviceSemaphore.DeviceHandle().raw, bytes)
    for owner_type in (native.CppBasePortChannel, PortChannel):
        owner = owner_type()
        for method in (owner.device_handle, owner.device_backend_handle, owner.device_no_atomic_handle):
            with pytest.raises(native.Error) as caught:
                method()
            assert caught.value.args[0] == int(ErrorCode.InvalidUsage)
            del caught
    with pytest.raises(TypeError):
        PortDevice2DeviceSemaphore()


@parametrize_mpi_groups(2)
def test_port_channel_host_backend_api(mpi_group: MpiGroup):
    from mscclpp import _mscclpp as native

    group, connections = create_group_and_connection(mpi_group, "NVLink")
    memory = GpuBuffer(8, dtype=np.int32)
    service = ProxyService()
    channels = group.make_port_channels(service, memory, connections)
    raw = group.make_semaphores(connections)[1 - group.my_rank]
    group.barrier()
    with pytest.raises(native.Error) as caught:
        PortDevice2DeviceSemaphore(raw)
    assert caught.value.args[0] == int(ErrorCode.InvalidUsage)
    del caught
    base = service.base_port_channel(service.add_semaphore(raw))
    assert isinstance(base.device_handle(), native.CppBasePortChannelDeviceHandle)
    for method in (base.device_backend_handle, base.device_no_atomic_handle):
        with pytest.raises(native.Error) as caught:
            method()
        assert caught.value.args[0] == int(ErrorCode.InvalidUsage)
        del caught
    for channel in channels.values():
        handle = channel.device_handle()
        assert isinstance(handle, native.CppPortChannelDeviceHandle)
        assert isinstance(handle.raw, bytes)
        for method in (channel.device_backend_handle, channel.device_no_atomic_handle):
            with pytest.raises(native.Error) as caught:
                method()
            assert caught.value.args[0] == int(ErrorCode.InvalidUsage)
            del caught


@parametrize_mpi_groups(2)
def test_port_channel_device_backend_api(mpi_group: MpiGroup):
    from mscclpp import _mscclpp as native

    local_support = (
        not is_hip
        and not getattr(native, "gpunetio_sdk_enabled", False)
        and os.environ.get("MSCCLPP_DISABLE_IB_TESTS", "0") == "0"
        and is_bulk_supported()
    )
    if not all(mpi_group.comm.allgather(local_support)):
        pytest.skip("Requires OSS CUDA GPUNetIO, enabled IB tests and SM90+ on every participating rank")
    group = CommGroup(mpi_group.comm)
    config = EndpointConfig(group.my_ib_device(group.my_rank % group.nranks_per_node))
    config.ib_mode = IbMode.Device
    peer = 1 - group.my_rank
    connections = group.make_connection([peer], config)
    raw = group.make_semaphores(connections)[peer]
    semaphore = PortDevice2DeviceSemaphore(raw)
    memory = GpuBuffer(8, dtype=np.int32)
    regions = group.register_tensor_with_connections(memory, connections)
    base = native.CppBasePortChannel(semaphore)
    bound = PortChannel(semaphore, regions[peer], regions[group.my_rank])
    with pytest.raises(native.Error) as caught:
        PortChannel(semaphore, native.CppRegisteredMemory(), regions[group.my_rank])
    assert caught.value.args[0] == int(ErrorCode.InvalidUsage)
    del caught
    semaphore_from_connection = PortDevice2DeviceSemaphore(group.communicator, connections[peer])
    assert isinstance(semaphore_from_connection.device_handle().raw, bytes)
    assert semaphore_from_connection.connection().transport() == connections[peer].transport()
    del semaphore, raw, regions
    for owner, handle_type in (
        (base, native.CppBasePortChannelDeviceBackendHandle),
        (bound, native.CppPortChannelDeviceBackendHandle),
    ):
        handle = owner.device_backend_handle()
        assert isinstance(handle, handle_type)
        assert isinstance(handle.raw, bytes)
        assert len(handle.raw) == len(handle_type().raw)
        with pytest.raises(native.Error) as caught:
            owner.device_handle()
        assert caught.value.args[0] == int(ErrorCode.InvalidUsage)
        del caught
        with pytest.raises(native.Error) as caught:
            owner.device_no_atomic_handle()
        assert caught.value.args[0] == int(ErrorCode.InvalidUsage)
        del caught
    group.barrier()


def test_receive_visibility_config_api():
    from mscclpp import _mscclpp as native

    config = EndpointConfig(Transport.RDMA0)
    assert config.ib_receive_visibility == ReceiveVisibility.Explicit
    config.ib_mode = IbMode.DeviceNoAtomic
    config.ib_receive_visibility = ReceiveVisibility.Implicit
    assert config.ib_receive_visibility == ReceiveVisibility.Implicit
    config.ib_mode = IbMode.Host
    with pytest.raises(native.Error, match="Implicit receive visibility requires") as caught:
        native.CppContext.create().create_endpoint(config)
    assert caught.value.args[0] == int(ErrorCode.InvalidUsage)


@parametrize_mpi_groups(2)
def test_port_channel_device_no_atomic_api(mpi_group: MpiGroup):
    from mscclpp import _mscclpp as native

    local_support = (
        not is_hip
        and getattr(native, "gpunetio_sdk_enabled", False)
        and os.environ.get("MSCCLPP_DISABLE_IB_TESTS", "0") == "0"
        and is_bulk_supported()
    )
    if not all(mpi_group.comm.allgather(local_support)):
        pytest.skip("Requires SDK CUDA GPUNetIO, enabled IB tests and SM90+ on every participating rank")
    group = CommGroup(mpi_group.comm)
    peer = 1 - group.my_rank
    data_direct_supported = True
    probe_error = None
    try:
        probe_config = EndpointConfig(group.my_ib_device(group.my_rank % group.nranks_per_node))
        probe_config.ib_mode = IbMode.DeviceNoAtomic
        native.CppContext.create().create_endpoint(probe_config)
    except Exception as err:
        if (
            isinstance(err, native.Error)
            and err.args[0] == int(ErrorCode.InvalidUsage)
            and "requires an mlx5 Data Direct protection domain" in str(err)
        ):
            data_direct_supported = False
        else:
            probe_error = f"rank {group.my_rank}: {err!r}"
    results = mpi_group.comm.allgather((data_direct_supported, probe_error))
    errors = [error for _, error in results if error]
    if errors:
        pytest.fail("; ".join(errors))
    if not all(supported for supported, _ in results):
        pytest.skip("Requires an mlx5 Data Direct protection domain on every participating rank")
    for visibility in (ReceiveVisibility.Explicit, ReceiveVisibility.Implicit):
        config = EndpointConfig(group.my_ib_device(group.my_rank % group.nranks_per_node))
        config.ib_mode = IbMode.DeviceNoAtomic
        config.ib_receive_visibility = visibility
        connections = group.make_connection([peer], config)
        raw = group.make_semaphores(connections)[peer]
        for legacy_sem in (Host2DeviceSemaphore, MemoryDevice2DeviceSemaphore):
            with pytest.raises(native.Error) as caught:
                legacy_sem(raw)
            assert caught.value.args[0] == int(ErrorCode.InvalidUsage)
            del caught
        semaphore = PortDevice2DeviceSemaphore(raw)
        with pytest.raises(native.Error) as caught:
            semaphore.device_handle()
        assert caught.value.args[0] == int(ErrorCode.InvalidUsage)
        del caught
        memory = GpuBuffer(8, dtype=np.int32)
        regions = group.register_tensor_with_connections(memory, connections)
        base = native.CppBasePortChannel(semaphore)
        bound = PortChannel(semaphore, regions[peer], regions[group.my_rank])
        del semaphore, raw, regions
        for owner, handle_type in (
            (base, native.CppBasePortChannelDeviceNoAtomicHandle),
            (bound, native.CppPortChannelDeviceNoAtomicHandle),
        ):
            handle = owner.device_no_atomic_handle()
            assert isinstance(handle, handle_type)
            assert isinstance(handle.raw, bytes)
            assert len(handle.raw) == len(handle_type().raw)
            for wrong in (owner.device_handle, owner.device_backend_handle):
                with pytest.raises(native.Error) as caught:
                    wrong()
                assert caught.value.args[0] == int(ErrorCode.InvalidUsage)
                del caught
        group.barrier()


@parametrize_mpi_groups(2, 4, 8, 16)
def test_h2h_semaphores(mpi_group: MpiGroup):
    if os.environ.get("MSCCLPP_DISABLE_IB_TESTS", "0") != "0":
        pytest.skip("IB tests are disabled via MSCCLPP_DISABLE_IB_TESTS=1")
    group = CommGroup(mpi_group.comm)
    tran = group.my_ib_device(group.my_rank % 8)
    endpoint = EndpointConfig(tran, Device(DeviceType.CPU))
    remote_nghrs = list(range(group.nranks))
    remote_nghrs.remove(group.my_rank)
    connections = {rank: group.communicator.connect(endpoint, rank) for rank in remote_nghrs}
    connections = {rank: conn.get() for rank, conn in connections.items()}

    semaphores = group.make_semaphores(connections)
    semaphores = {rank: Host2HostSemaphore(sema) for rank, sema in semaphores.items()}
    for rank in connections:
        semaphores[rank].signal()

    for rank in connections:
        semaphores[rank].wait()
    group.barrier()


@parametrize_mpi_groups(2, 4, 8, 16)
def test_h2h_semaphores_gil_release(mpi_group: MpiGroup):
    if os.environ.get("MSCCLPP_DISABLE_IB_TESTS", "0") != "0":
        pytest.skip("IB tests are disabled via MSCCLPP_DISABLE_IB_TESTS=1")
    group = CommGroup(mpi_group.comm)
    tran = group.my_ib_device(group.my_rank % 8)
    endpoint = EndpointConfig(tran, Device(DeviceType.CPU))
    remote_nghrs = list(range(group.nranks))
    remote_nghrs.remove(group.my_rank)
    connections = {rank: group.communicator.connect(endpoint, rank) for rank in remote_nghrs}
    connections = {rank: conn.get() for rank, conn in connections.items()}

    semaphores = group.make_semaphores(connections)
    semaphores = {rank: Host2HostSemaphore(sema) for rank, sema in semaphores.items()}

    def target_wait(sems, conns):
        for rank in conns:
            sems[rank].wait(-1)

    def target_signal(sems, conns):
        # sleep 1 sec to let target_wait() starts a bit earlier
        time.sleep(1)
        # if wait() doesn't release GIL, this will block forever
        for rank in conns:
            sems[rank].signal()

    wait_thread = threading.Thread(target=target_wait, args=(semaphores, connections))
    signal_thread = threading.Thread(target=target_signal, args=(semaphores, connections))
    wait_thread.start()
    signal_thread.start()
    signal_thread.join()
    wait_thread.join()

    group.barrier()


@parametrize_mpi_groups(8)
@pytest.mark.skipif(is_nvls_supported() is False, reason="NVLS is not supported")
def test_nvls_connection(mpi_group: MpiGroup):
    if all_ranks_on_the_same_node(mpi_group) is False:
        pytest.skip("cannot use nvls for cross node")
    group = CommGroup(mpi_group.comm)
    all_ranks = list(range(group.nranks))
    nvls_connection = group.make_connection(all_ranks, Transport.CudaIpc, use_switch=True)
    memory1 = GpuBuffer(2**29, np.uint8)
    memory2 = GpuBuffer(2**29, np.uint8)
    memory3 = GpuBuffer(2**29, np.uint8)
    mem_handle1 = nvls_connection.bind_allocated_memory(memory1.data.ptr, memory1.allocation_size)
    mem_handle2 = nvls_connection.bind_allocated_memory(memory2.data.ptr, memory2.allocation_size)
    with pytest.raises(Exception):
        mem_handle3 = nvls_connection.bind_allocated_memory(memory3.data.ptr, memory3.allocation_size)
    # the memory is freed on the destructor of mem_handle2
    mem_handle2 = None
    mem_handle3 = nvls_connection.bind_allocated_memory(memory3.data.ptr, memory3.allocation_size)


class MscclppKernel:
    def __init__(
        self,
        test_name,
        my_rank=None,
        nranks=None,
        semaphore_or_channels=None,
        tensor=None,
        use_packet=False,
        scratch=None,
        fifo=None,
        nvls_mem_handle=None,
        nvls_buffer_size=None,
    ):
        file_dir = os.path.dirname(os.path.abspath(__file__))
        if test_name == "h2d_semaphore":
            self._kernel = KernelBuilder(
                file="h2d_semaphore_test.cu", kernel_name="h2d_semaphore", file_dir=file_dir
            ).get_compiled_kernel()
            self.nblocks = 1
            self.nthreads = nranks
        elif test_name == "d2d_semaphore":
            self._kernel = KernelBuilder(
                file="d2d_semaphore_test.cu", kernel_name="d2d_semaphore", file_dir=file_dir
            ).get_compiled_kernel()
            self.nblocks = 1
            self.nthreads = nranks
        elif test_name == "memory_channel":
            self._kernel = KernelBuilder(
                file="memory_channel_test.cu", kernel_name="memory_channel", file_dir=file_dir
            ).get_compiled_kernel()
            self.nblocks = nranks
            self.nthreads = 1024
        elif test_name == "fifo":
            self._kernel = KernelBuilder(
                file="fifo_test.cu", kernel_name="fifo", file_dir=file_dir
            ).get_compiled_kernel()
            self.nblocks = 1
            self.nthreads = 1
        elif test_name == "proxy":
            self._kernel = KernelBuilder(
                file="proxy_test.cu", kernel_name="proxy", file_dir=file_dir
            ).get_compiled_kernel()
            self.nblocks = 1
            self.nthreads = nranks
        elif test_name == "port_channel":
            self._kernel = KernelBuilder(
                file="port_channel_test.cu", kernel_name="port_channel", file_dir=file_dir
            ).get_compiled_kernel()
            self.nblocks = 1
            self.nthreads = 1024
        elif test_name == "nvls":
            self._kernel = KernelBuilder(
                file="nvls_test.cu", kernel_name="nvls_test", file_dir=file_dir
            ).get_compiled_kernel()
            self.nblocks = 64
            self.nthreads = 1024
        else:
            assert False

        self.params = b""
        if semaphore_or_channels != None:
            first_arg = next(iter(semaphore_or_channels.values()))
            size_of_semaphore_or_channels = len(first_arg.device_handle().raw)
            device_handles = []
            for rank in range(nranks):
                if rank == my_rank:
                    device_handles.append(
                        bytes(size_of_semaphore_or_channels)
                    )  # just zeros for semaphores that do not exist
                else:
                    device_handles.append(semaphore_or_channels[rank].device_handle().raw)
            # keep a reference to the device handles so that they don't get garbage collected
            self._d_semaphore_or_channels = GpuBuffer.from_numpy(memoryview(b"".join(device_handles)), dtype=np.uint8)

        if test_name in ["h2d_semaphore", "d2d_semaphore", "memory_channel", "port_channel"]:
            self.params += pack(self._d_semaphore_or_channels, my_rank, nranks)
            if test_name == "memory_channel":
                self.params += pack(tensor.size, use_packet)
            if test_name == "port_channel":
                self.params += pack(tensor, scratch, tensor.size, use_packet)
        elif test_name == "fifo":
            self.params = fifo.device_handle().raw
        elif test_name == "proxy":
            self.params = pack(my_rank, nranks) + fifo.raw + pack(self._d_semaphore_or_channels)
        elif test_name == "nvls":
            self.params = (
                nvls_mem_handle.device_handle().raw
                + pack(self._d_semaphore_or_channels)
                + pack(my_rank, nranks, nvls_buffer_size)
            )

    def __call__(self):
        return self._kernel.launch_kernel(self.params, self.nblocks, self.nthreads, 0, None)


@parametrize_mpi_groups(2, 4, 8, 16)
@pytest.mark.parametrize("connection_type", ["NVLink", "IB"])
def test_h2d_semaphores(mpi_group: MpiGroup, connection_type: str):
    def signal(semaphores):
        for rank in semaphores:
            semaphores[rank].signal()

    group, connections = create_group_and_connection(mpi_group, connection_type)

    semaphores = group.make_semaphores(connections)
    semaphores = {rank: Host2DeviceSemaphore(sema) for rank, sema in semaphores.items()}
    kernel = MscclppKernel("h2d_semaphore", group.my_rank, group.nranks, semaphores)
    kernel()

    # workaround: use a separate thread to to let cudaMemcpyAsync run concurrently with the kernel
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(signal, semaphores)

    device_synchronize()
    group.barrier()


@parametrize_mpi_groups(2, 4, 8, 16)
def test_d2d_semaphores(mpi_group: MpiGroup):
    group, connections = create_group_and_connection(mpi_group, "NVLink")

    semaphores = group.make_semaphores(connections)
    semaphores = {rank: MemoryDevice2DeviceSemaphore(sema) for rank, sema in semaphores.items()}
    group.barrier()
    kernel = MscclppKernel("d2d_semaphore", group.my_rank, group.nranks, semaphores)
    kernel()
    device_synchronize()
    group.barrier()


@parametrize_mpi_groups(2, 4, 8, 16)
@pytest.mark.parametrize("nelem", [2**i for i in [10, 15, 20]])
@pytest.mark.parametrize("use_packet", [False, True])
def test_memory_channels(mpi_group: MpiGroup, nelem: int, use_packet: bool):
    xp = array_module()
    group, connections = create_group_and_connection(mpi_group, "NVLink")

    memory = GpuBuffer(nelem, dtype=np.int32)
    if use_packet:
        scratch = GpuBuffer(nelem * 2, dtype=np.int32)
    else:
        scratch = None
    nelemPerRank = nelem // group.nranks
    view = memory[(nelemPerRank * group.my_rank) : (nelemPerRank * (group.my_rank + 1))]
    copy_to(view, xp.full(view.shape, group.my_rank + 1, dtype=np.int32))
    memory_expected = xp.zeros(memory.shape, dtype=np.int32)
    for rank in range(group.nranks):
        memory_expected[(nelemPerRank * rank) : (nelemPerRank * (rank + 1))] = rank + 1

    if use_packet:
        registered_scratch_memory = group.register_local_memory(scratch, connections)
        channels = group.make_memory_channels_with_scratch(memory, registered_scratch_memory, connections)
    else:
        channels = group.make_memory_channels(memory, connections)
    kernel = MscclppKernel("memory_channel", group.my_rank, group.nranks, channels, memory, use_packet, scratch)

    group.barrier()
    kernel()
    device_synchronize()
    group.barrier()
    assert bool(xp.array_equal(to_array(memory), memory_expected))


@parametrize_mpi_groups(2, 4, 8, 16)
def test_fifo(
    mpi_group: MpiGroup,
):
    fifo = Fifo()
    kernel = MscclppKernel("fifo", fifo=fifo)

    kernel()
    poll_for = 100
    for _ in range(poll_for):
        trigger = fifo.poll()
        if trigger is not None and trigger.fst == 123:
            return
        time.sleep(0.1)
    assert False


@parametrize_mpi_groups(2, 4, 8, 16)
@pytest.mark.parametrize("nelem", [2**i for i in [10, 15, 20]])
@pytest.mark.parametrize("connection_type", ["IB", "NVLink"])
def test_proxy(mpi_group: MpiGroup, nelem: int, connection_type: str):
    xp = array_module()
    group, connections = create_group_and_connection(mpi_group, connection_type)

    memory = GpuBuffer(nelem, dtype=np.int32)
    nelemPerRank = nelem // group.nranks
    nelemPerRank * memory.itemsize
    view = memory[(nelemPerRank * group.my_rank) : (nelemPerRank * (group.my_rank + 1))]
    copy_to(view, xp.full(view.shape, group.my_rank + 1, dtype=np.int32))
    memory_expected = xp.zeros(memory.shape, dtype=np.int32)
    for rank in range(group.nranks):
        memory_expected[(nelemPerRank * rank) : (nelemPerRank * (rank + 1))] = rank + 1
    group.barrier()
    all_reg_memories = group.register_tensor_with_connections(memory, connections)

    semaphores = group.make_semaphores(connections)

    list_sem = []
    list_reg_mem = []
    first_sem = next(iter(semaphores.values()))
    for rank in range(group.nranks):
        if rank in connections:
            list_sem.append(semaphores[rank])
        else:
            list_sem.append(first_sem)

        list_reg_mem.append(all_reg_memories[rank])

    proxy = _ext.MyProxyService(group.my_rank, group.nranks, nelem * memory.itemsize, list_reg_mem, list_sem)

    fifo_device_handle = proxy.fifo_device_handle()

    kernel = MscclppKernel(
        "proxy",
        my_rank=group.my_rank,
        nranks=group.nranks,
        semaphore_or_channels={rank: Host2DeviceSemaphore(sema) for rank, sema in semaphores.items()},
        fifo=fifo_device_handle,
    )
    proxy.start()
    group.barrier()
    kernel()
    device_synchronize()
    proxy.stop()
    group.barrier()
    assert bool(xp.array_equal(to_array(memory), memory_expected))


@parametrize_mpi_groups(2, 4, 8, 16)
@pytest.mark.parametrize("nelem", [2**i for i in [10, 15, 20]])
@pytest.mark.parametrize("connection_type", ["NVLink", "IB"])
@pytest.mark.parametrize("use_packet", [False, True])
def test_port_channel(mpi_group: MpiGroup, nelem: int, connection_type: str, use_packet: bool):
    xp = array_module()
    group, connections = create_group_and_connection(mpi_group, connection_type)

    memory = GpuBuffer(nelem, dtype=np.int32)
    if use_packet:
        scratch = GpuBuffer(nelem * 2, dtype=np.int32)
    else:
        scratch = GpuBuffer(1, dtype=np.int32)  # just so that we can pass a valid ptr
    nelemPerRank = nelem // group.nranks
    nelemPerRank * memory.itemsize
    view = memory[(nelemPerRank * group.my_rank) : (nelemPerRank * (group.my_rank + 1))]
    copy_to(view, xp.full(view.shape, group.my_rank + 1, dtype=np.int32))
    memory_expected = xp.zeros(memory.shape, dtype=np.int32)
    for rank in range(group.nranks):
        memory_expected[(nelemPerRank * rank) : (nelemPerRank * (rank + 1))] = rank + 1
    group.barrier()

    proxy_service = ProxyService()
    if use_packet:
        memory_to_register = scratch
    else:
        memory_to_register = memory
    channels = group.make_port_channels(proxy_service, memory_to_register, connections)

    kernel = MscclppKernel(
        "port_channel",
        my_rank=group.my_rank,
        nranks=group.nranks,
        semaphore_or_channels=channels,
        tensor=memory,
        use_packet=use_packet,
        scratch=scratch,
    )
    proxy_service.start_proxy()
    group.barrier()
    kernel()
    device_synchronize()
    proxy_service.stop_proxy()
    group.barrier()
    assert bool(xp.array_equal(to_array(memory), memory_expected))


@parametrize_mpi_groups(4, 8)
@pytest.mark.skipif(is_nvls_supported() is False, reason="NVLS is not supported")
def test_nvls(mpi_group: MpiGroup):
    group, nvls_connection = create_group_and_connection(mpi_group, "NVLS")
    memory = GpuBuffer(2**21, dtype=np.uint8)
    nbytes = 2**21
    mem_handle = nvls_connection.bind_allocated_memory(memory.data.ptr, memory.allocation_size)

    nvlinks_connections = create_connection(group, "NVLink")
    semaphores = group.make_semaphores(nvlinks_connections)
    semaphores = {rank: MemoryDevice2DeviceSemaphore(sema) for rank, sema in semaphores.items()}

    kernel = MscclppKernel(
        "nvls",
        my_rank=group.my_rank,
        nranks=group.nranks,
        nvls_mem_handle=mem_handle,
        nvls_buffer_size=nbytes,
        semaphore_or_channels=semaphores,
    )

    kernel()
    device_synchronize()
    group.barrier()


@parametrize_mpi_groups(2)
@pytest.mark.parametrize("filename", ["allreduce.json", "allreduce_packet.json"])
def test_executor(mpi_group: MpiGroup, filename: str):
    if all_ranks_on_the_same_node(mpi_group) is False:
        pytest.skip("algo not support cross node")
    project_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    mscclpp_group = CommGroup(mpi_group.comm)
    executor = Executor(mscclpp_group.communicator)
    npkit_dump_dir = env().npkit_dump_dir
    if npkit_dump_dir != "":
        npkit.init(mscclpp_group.my_rank)
    execution_plan = ExecutionPlan(
        os.path.join(project_dir, "test", "execution-files", filename), mscclpp_group.my_rank
    )

    nelems = 1024 * 1024
    xp = array_module()
    xp.random.seed(42)
    buffer = xp.random.random(nelems).astype(np.float16)
    sub_arrays = xp.split(buffer, mpi_group.comm.size)
    nelems_per_rank = int(nelems / mpi_group.comm.size)
    sendbuf = to_buffer(sub_arrays[mpi_group.comm.rank])
    expected = xp.zeros(nelems_per_rank, dtype=np.float16)
    for i in range(mpi_group.comm.size):
        expected += sub_arrays[i]
    mscclpp_group.barrier()

    with ExitStack() as streams:
        stream = create_stream(non_blocking=True)
        streams.callback(stream_destroy, stream)
        stream_ptr = int(stream)
        executor.execute(
            mpi_group.comm.rank,
            sendbuf.data.ptr,
            sendbuf.data.ptr,
            sendbuf.nbytes,
            sendbuf.nbytes,
            DataType.float16,
            execution_plan,
            stream_ptr,
        )
        stream_synchronize(stream)
        assert bool(xp.allclose(to_array(sendbuf), expected, atol=1e-3 * mpi_group.comm.size))

        mscclpp_group.barrier()
        executor.reset()
        mscclpp_group.barrier()
        copy_to(sendbuf, sub_arrays[mpi_group.comm.rank])
        executor.execute(
            mpi_group.comm.rank,
            sendbuf.data.ptr,
            sendbuf.data.ptr,
            sendbuf.nbytes,
            sendbuf.nbytes,
            DataType.float16,
            execution_plan,
            stream_ptr,
        )
        stream_synchronize(stream)
        assert bool(xp.allclose(to_array(sendbuf), expected, atol=1e-3 * mpi_group.comm.size))

        if npkit_dump_dir is not None:
            npkit.dump(npkit_dump_dir)
            npkit.shutdown()
