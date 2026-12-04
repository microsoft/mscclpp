# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""EP CLI validation without MPI bootstrap or a CUDA device."""

import sys
from types import ModuleType
from unittest.mock import patch

import pytest

pytest.importorskip("torch")


@pytest.fixture
def parse_cli(monkeypatch):
    mpi4py = ModuleType("mpi4py")
    mpi4py.MPI = None
    with patch.dict(sys.modules, {"mpi4py": mpi4py}):
        from mscclpp_benchmark.ep.bench import parse_args

        def parse(backend, mode, dtype, layout):
            argv = ["bench", "--backend", backend, "--mode", mode, "--dispatch-dtype", dtype]
            if layout is not None:
                argv.extend(["--ep-layout", layout])
            monkeypatch.setattr(sys, "argv", argv)
            return parse_args()

        yield parse


@pytest.mark.parametrize(
    "mode,layout",
    [("latency", "rank_major"), ("throughput", None), ("throughput", "token_major"), ("throughput", "rank_major")],
)
def test_mscclpp_mxfp8_supported_layouts(parse_cli, mode, layout):
    args = parse_cli("mscclpp", mode, "mxfp8_e4m3", layout)
    assert (args.mode, args.ep_layout, args.dispatch_dtype) == (mode, layout, "mxfp8_e4m3")


@pytest.mark.parametrize(
    "mode,layout",
    [("latency", None), ("latency", "token_major"), ("latency", "expert_major"), ("throughput", "expert_major")],
)
def test_mscclpp_mxfp8_rejects_unsupported_layouts(parse_cli, mode, layout):
    with pytest.raises(SystemExit, match="latency rank_major or throughput token_major/rank_major"):
        parse_cli("mscclpp", mode, "mxfp8_e4m3", layout)


@pytest.mark.parametrize("layout", [None, "token_major", "rank_major", "expert_major"])
def test_mscclpp_static_fp8_still_rejects_throughput(parse_cli, layout):
    with pytest.raises(SystemExit, match="requires --mode latency --ep-layout rank_major"):
        parse_cli("mscclpp", "throughput", "fp8_e4m3_static", layout)


def test_mscclpp_static_fp8_still_accepts_latency_rank_major(parse_cli):
    assert parse_cli("mscclpp", "latency", "fp8_e4m3_static", "rank_major").dispatch_dtype == "fp8_e4m3_static"


@pytest.mark.parametrize("backend", ["nccl", "all"])
def test_mxfp8_still_rejects_nccl(parse_cli, backend):
    with pytest.raises(SystemExit, match="supported only by mscclpp and deepep"):
        parse_cli(backend, "throughput", "mxfp8_e4m3", "rank_major")
