#!/bin/bash
# Run the unified MoE/EP benchmark (python -m mscclpp_benchmark.moe_bench) for each case below,
# then write results.json, results.csv and summary.md to EP_BENCH_LOG_DIR. All cases run even
# if one fails; the script exits non-zero if any case failed. Run install-ep-backends.sh first.
#
# Cases:
#   comm-<mode>-<comm>   EP dispatch + combine only (--backend unfused --compute none) for
#                        MSCCL++ EP, NCCL-EP and DeepEP in latency and throughput modes.
#                        Uses EP_BENCH_COMM_WORKLOAD.
#   layer-unfused-<comm> Full MoE layer: EP dispatch, FlashInfer MXFP8/MXFP4 SwiGLU grouped GEMM
#                        and EP combine (--backend unfused --compute flashinfer).
#   layer-fused-megamoe  Full MoE layer as one fused MSCCL++ MegaMoE kernel (--backend megamoe,
#                        W4A8 MXFP4/MXFP8). Skipped when MSCCL++ is built without MegaMoE.
#                        Layer cases use EP_BENCH_LAYER_WORKLOAD.
#
# Each case runs in a separate mpirun so DeepEP can load its own NCCL and nvcc.
#
# Environment overrides:
#   EP_BENCH_CASES        case IDs to run (default: all cases above)
#   EP_BENCH_COMM_WORKLOAD   workload of the comm cases (default: DeepSeek-V3-style decode workload)
#   EP_BENCH_LAYER_WORKLOAD  workload of the layer cases (default: a hidden/intermediate size that
#                            MegaMoE's prebuilt W4A8 kernels support)
#   EP_BENCH_COMMON_ARGS  arguments added to every case (default: timing, --check, --profile-kernels)
#   EP_BENCH_FUSED_ARGS   extra arguments for the fused MegaMoE case (default: W4A8 dtypes)
#   EP_BENCH_TIMEOUT      per-case timeout in seconds (default: 1800)
#   EP_BENCH_NP           total MPI ranks (default: GPUs on this node)
#   EP_BENCH_HOSTFILE     MPI hostfile for multi-node runs (default: unset, single node)
#   EP_BENCH_PPN          ranks per node with a hostfile (default: GPUs on this node)
#   EP_BENCH_TCP_IF       Open MPI btl_tcp_if_include value for multi-node runs
#   EP_BENCH_LOG_DIR      where logs and results are written (default: /tmp/ep-benchmark)
#   EP_BACKEND_ENV        file written by install-ep-backends.sh (default: /tmp/ep-backend-env)
#   EP_VERSIONS_FILE      versions JSON written by install-ep-backends.sh
#                         (default: /tmp/ep-backend-versions.json)
#   MASTER_ADDR / MASTER_PORT  torch.distributed rendezvous (default: 127.0.0.1 / 51703)
#   NCCL_IB_DISABLE       default 1; single-node runs use NVLink

set -euo pipefail

NUM_GPUS="$(nvidia-smi --list-gpus | wc -l)"
EP_BENCH_COMM_WORKLOAD="${EP_BENCH_COMM_WORKLOAD:---tokens 128 --hidden 7168 --num-experts 256 --top-k 8 --routing balanced}"
EP_BENCH_LAYER_WORKLOAD="${EP_BENCH_LAYER_WORKLOAD:---tokens 128 --hidden 4096 --intermediate 4608 --num-experts 256 --top-k 8 --routing balanced}"
EP_BENCH_COMMON_ARGS="${EP_BENCH_COMMON_ARGS:---warmup 10 --iterations 50 --check --profile-kernels}"
EP_BENCH_FUSED_ARGS="${EP_BENCH_FUSED_ARGS:---weight-dtype mxfp4 --activation-dtype mxfp8}"
EP_BENCH_TIMEOUT="${EP_BENCH_TIMEOUT:-1800}"
EP_BENCH_NP="${EP_BENCH_NP:-${NUM_GPUS}}"
EP_BENCH_PPN="${EP_BENCH_PPN:-${NUM_GPUS}}"
EP_BENCH_LOG_DIR="${EP_BENCH_LOG_DIR:-/tmp/ep-benchmark}"
EP_BACKEND_ENV="${EP_BACKEND_ENV:-/tmp/ep-backend-env}"
EP_VERSIONS_FILE="${EP_VERSIONS_FILE:-/tmp/ep-backend-versions.json}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-51703}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

# Case table: id|group|comm|layer arguments. Groups map to summary tables in summarize_ep_benchmark.py.
# NCCL-EP throughput does not support --graph layer, so throughput runs eagerly for every backend.
LATENCY_COMM="--backend unfused --compute none --comm-mode latency --graph layer"
THROUGHPUT_COMM="--backend unfused --compute none --comm-mode throughput --combine-mode rank_local_reduce --graph none"
LAYER_UNFUSED="--backend unfused --compute flashinfer --comm-mode latency --graph layer"
CASES=(
    "comm-latency-mscclpp|comm-latency|mscclpp-ep|${LATENCY_COMM} --comm mscclpp-ep --layout expert_major --combine-mode direct_send"
    "comm-latency-nccl|comm-latency|nccl-ep|${LATENCY_COMM} --comm nccl-ep --layout expert_major --combine-mode rank_local_reduce"
    "comm-latency-deepep|comm-latency|deepep|${LATENCY_COMM} --comm deepep --layout expert_major --combine-mode direct_send"
    "comm-throughput-mscclpp|comm-throughput|mscclpp-ep|${THROUGHPUT_COMM} --comm mscclpp-ep"
    "comm-throughput-nccl|comm-throughput|nccl-ep|${THROUGHPUT_COMM} --comm nccl-ep"
    "comm-throughput-deepep|comm-throughput|deepep|${THROUGHPUT_COMM} --comm deepep"
    "layer-unfused-mscclpp|layer|mscclpp-ep|${LAYER_UNFUSED} --comm mscclpp-ep"
    "layer-unfused-nccl|layer|nccl-ep|${LAYER_UNFUSED} --comm nccl-ep"
    "layer-unfused-deepep|layer|deepep|${LAYER_UNFUSED} --comm deepep"
    "layer-fused-megamoe|layer|megamoe|--backend megamoe --graph layer ${EP_BENCH_FUSED_ARGS}"
)
ALL_CASE_IDS=""
for spec in "${CASES[@]}"; do
    ALL_CASE_IDS+="${spec%%|*} "
done
EP_BENCH_CASES="${EP_BENCH_CASES:-${ALL_CASE_IDS}}"
for id in ${EP_BENCH_CASES}; do
    if [[ " ${ALL_CASE_IDS} " != *" ${id} "* ]]; then
        echo "ERROR: unknown case '${id}'; known cases: ${ALL_CASE_IDS}" >&2
        exit 1
    fi
done

DEEPEP_PYTHONPATH=""
DEEPEP_CUDA_HOME=""
if [ -f "${EP_BACKEND_ENV}" ]; then
    # shellcheck disable=SC1090
    source "${EP_BACKEND_ENV}"
fi

MPI_ARGS=(--allow-run-as-root --bind-to none -np "${EP_BENCH_NP}")
if [ -n "${EP_BENCH_HOSTFILE:-}" ]; then
    MPI_ARGS+=(-hostfile "${EP_BENCH_HOSTFILE}" -npernode "${EP_BENCH_PPN}")
fi
if [ -n "${EP_BENCH_TCP_IF:-}" ]; then
    MPI_ARGS+=(-mca btl_tcp_if_include "${EP_BENCH_TCP_IF}")
fi
for var in MASTER_ADDR MASTER_PORT NCCL_IB_DISABLE PATH LD_LIBRARY_PATH; do
    MPI_ARGS+=(-x "${var}")
done

mkdir -p "${EP_BENCH_LOG_DIR}"
rm -f "${EP_BENCH_LOG_DIR}"/ep-*.log "${EP_BENCH_LOG_DIR}"/ep-*.status "${EP_BENCH_LOG_DIR}"/ep-*.json
if [ -f "${EP_VERSIONS_FILE}" ]; then
    cp "${EP_VERSIONS_FILE}" "${EP_BENCH_LOG_DIR}/versions.json"
fi
CASES_FILE="${EP_BENCH_LOG_DIR}/cases.tsv"
printf 'id\tgroup\tcomm\tworkload\targs\n' > "${CASES_FILE}"
# Run outside the repository so Python imports the installed packages.
cd /tmp

# The fused backend exists only when MSCCL++ is built with MSCCLPP_BUILD_EXT_MEGAMOE=ON.
megamoe_available() {
    python - <<'PY' 2>/dev/null
import sys

from mscclpp_benchmark.moe_bench import list_backends

if "megamoe" not in list_backends():
    sys.exit(1)
from mscclpp.megamoe import is_available

sys.exit(0 if is_available() else 1)
PY
}

failed=0
for spec in "${CASES[@]}"; do
    IFS='|' read -r id group comm args <<< "${spec}"
    if [[ " ${EP_BENCH_CASES} " != *" ${id} "* ]]; then
        continue
    fi
    workload="${EP_BENCH_COMM_WORKLOAD}"
    if [ "${group}" = layer ]; then
        workload="${EP_BENCH_LAYER_WORKLOAD}"
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "${id}" "${group}" "${comm}" "${workload}" "${args}" >> "${CASES_FILE}"
    log="${EP_BENCH_LOG_DIR}/ep-${id}.log"
    status_file="${EP_BENCH_LOG_DIR}/ep-${id}.status"
    json="${EP_BENCH_LOG_DIR}/ep-${id}.json"

    if [ "${comm}" = megamoe ] && ! megamoe_available; then
        echo "=== Skipping ${id}: MSCCL++ is not built with MegaMoE (MSCCLPP_BUILD_EXT_MEGAMOE=ON)" | tee "${log}"
        echo "skipped" > "${status_file}"
        continue
    fi

    backend_mpi_args=(-x "CUDA_HOME=${CUDA_HOME}")
    if [ "${comm}" = deepep ]; then
        if [ -z "${DEEPEP_PYTHONPATH}" ] || [ -z "${DEEPEP_CUDA_HOME}" ]; then
            echo "ERROR: DeepEP's NCCL or CUDA is unknown; run install-ep-backends.sh first" >&2
            exit 1
        fi
        # DeepEP JIT-compiles kernels with ${CUDA_HOME}/bin/nvcc.
        backend_mpi_args=(-x "PYTHONPATH=${DEEPEP_PYTHONPATH}" -x "CUDA_HOME=${DEEPEP_CUDA_HOME}")
    fi

    echo "=== Unified MoE benchmark: case=${id}, ranks=${EP_BENCH_NP}"
    status=0
    # shellcheck disable=SC2086
    timeout -k 10 "${EP_BENCH_TIMEOUT}" mpirun "${MPI_ARGS[@]}" "${backend_mpi_args[@]}" \
        python -m mscclpp_benchmark.moe_bench ${args} ${workload} ${EP_BENCH_COMMON_ARGS} \
        --json-output "${json}" \
        2>&1 | tee "${log}" || status=$?
    echo "${status}" > "${status_file}"
    if [ "${status}" -ne 0 ]; then
        echo "ERROR: case=${id} failed with exit code ${status}" >&2
        failed=1
    fi
done

echo
echo "=== Comparison summary"
python "${SCRIPT_DIR}/summarize_ep_benchmark.py" "${EP_BENCH_LOG_DIR}" \
    --common-args "${EP_BENCH_COMMON_ARGS}" --versions-file "${EP_BENCH_LOG_DIR}/versions.json"

exit "${failed}"
