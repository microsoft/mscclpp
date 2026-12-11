# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

# Regression test for the resident-grid cap of default_allreduce_rsag_zero_copy.
#
# From 64 MiB the default launch uses 128 blocks of 1024 threads, which synchronize through a grid-wide barrier, so all
# of them must be resident at once. On GPUs with fewer than 128 SMs (e.g. A100 with 108), instantiations above 32
# registers per thread fit only one block per SM; uint8 MIN is one of them. Without the cap the kernel never completes.
# On GPUs that fit 128 blocks anyway (e.g. H100, B200) this test passes with or without the cap.
#
# Run with:
#   mpirun -np 2 pytest python/test/test_allreduce_resident_grid.py -v

import time

import numpy as np
import pytest

from mscclpp import CommGroup, DataType, GpuBuffer, ReduceOp
from mscclpp._mscclpp import is_hip
from mscclpp.ext import AlgorithmCollectionBuilder
from mscclpp_benchmark.arrays import array_module, copy_to, to_array
from .mscclpp_mpi import MpiGroup, parametrize_mpi_groups, mpi_group  # noqa: F401

SIZE = 64 << 20  # bytes; the smallest size that launches 128 blocks by default
TIMEOUT_S = 120

cp = array_module()
pytestmark = [
    pytest.mark.skipif(cp is np, reason="needs CuPy for streams and graph capture"),
    # The failure needs a GPU with fewer than 128 SMs; AMD GPUs this runs on have more compute units than that.
    pytest.mark.skipif(is_hip, reason="the 128-block residency limit only matters on NVIDIA GPUs with < 128 SMs"),
]


def _rank_values(xp, n, rank):
    return ((xp.arange(n, dtype=xp.uint32) * 7 + rank * 13) % 251).astype(xp.uint8)


def _wait(stream, what):
    deadline = time.monotonic() + TIMEOUT_S
    while not stream.done:
        if time.monotonic() > deadline:
            pytest.fail(
                f"{what} did not finish within {TIMEOUT_S} s; the grid-wide barrier may be waiting for blocks "
                f"that can never become resident"
            )
        time.sleep(0.01)


@parametrize_mpi_groups(2, 4, 8)
@pytest.mark.parametrize("use_graph", [False, True])
def test_rsag_zero_copy_default_grid_uint8_min(mpi_group: MpiGroup, use_graph: bool):
    rank = mpi_group.comm.rank
    world_size = mpi_group.comm.size

    comm_group = CommGroup(mpi_group.comm)
    scratch = GpuBuffer(1 << 27, dtype=np.uint8)
    AlgorithmCollectionBuilder.reset()
    algorithms = AlgorithmCollectionBuilder().build_default_algorithms(
        scratch_buffer=scratch.data.ptr, scratch_buffer_size=scratch.nbytes, rank=comm_group.my_rank
    )
    algo = {a.name: a for a in algorithms}.get("default_allreduce_rsag_zero_copy")
    if algo is None:
        pytest.skip("default_allreduce_rsag_zero_copy not available")

    buf = GpuBuffer(SIZE, dtype=np.uint8)
    copy_to(buf, _rank_values(cp, SIZE, rank))
    expected = _rank_values(cp, SIZE, 0)
    for r in range(1, world_size):
        expected = cp.minimum(expected, _rank_values(cp, SIZE, r))

    stream = cp.cuda.Stream(non_blocking=True)

    def launch():
        return algo.execute(
            comm=comm_group.communicator,
            input_buffer=buf.data.ptr,
            output_buffer=buf.data.ptr,
            input_size=SIZE,
            output_size=SIZE,
            dtype=DataType.uint8,
            op=ReduceOp.MIN,
            stream=stream.ptr,
            nblocks=0,  # default geometry: 128 blocks of 1024 threads at this size
            nthreads_per_block=0,
            symmetric_memory=True,
        )

    if use_graph:
        stream.begin_capture()
        ret = launch()
        graph = stream.end_capture()
        assert ret == 0, f"allreduce capture failed with error code {ret}"
        for _ in range(2):  # MIN is idempotent, so replaying keeps the expected result
            graph.launch(stream)
        _wait(stream, "graph replay of allreduce(uint8, MIN, 64 MiB)")
    else:
        ret = launch()
        assert ret == 0, f"allreduce failed with error code {ret}"
        _wait(stream, "allreduce(uint8, MIN, 64 MiB)")

    result = to_array(buf)
    wrong = int(cp.count_nonzero(result != expected))
    algo.reset()
    assert wrong == 0, f"{wrong} of {SIZE} elements differ from the expected minimum"
