#!/bin/bash
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
#
# Run the unified MoE layer benchmark across configured backends and routings, then write
# results.json, results.csv, and summary.md to MOE_BENCH_LOG_DIR. All cases run even if one
# fails; the script exits non-zero if any failed.
#
# Environment overrides:
#   MOE_BENCH_CASES       space-separated case specs:
#                         unfused:<comm>:<comm_mode>:<layout> or megamoe:<weight>:<act>
#                         (default: "unfused:mscclpp-ep:latency:expert_major unfused:nccl-ep:latency:expert_major")
#   MOE_BENCH_ROUTINGS    space-separated routing presets (default: "balanced zipf_skewed")
#   MOE_BENCH_ARGS        extra workload arguments (default: --tokens 128 --hidden 4096 --intermediate 4608 --experts-per-rank 16 --top-k 8 --graph layer --graph-batch 10 --check)
#   MOE_BENCH_NP          total MPI ranks (default: GPUs on this node)
#   MOE_BENCH_HOSTFILE    MPI hostfile for multi-node runs (default: unset, single node)
#   MOE_BENCH_PPN         ranks per node with a hostfile (default: GPUs on this node)
#   MOE_BENCH_TCP_IF      Open MPI btl_tcp_if_include value for multi-node runs
#   MOE_BENCH_LOG_DIR     where JSON summaries, logs, and reports are written (default: /tmp/moe-benchmark)
#   EP_VERSIONS_FILE      optional versions JSON written by install-ep-backends.sh
#   MASTER_ADDR / MASTER_PORT  torch.distributed rendezvous (default: 127.0.0.1 / 51704)
#   NCCL_IB_DISABLE       default 1; single-node NVLink runs do not need IB

set -euo pipefail

NUM_GPUS="$(nvidia-smi --list-gpus | wc -l)"
MOE_BENCH_CASES="${MOE_BENCH_CASES:-unfused:mscclpp-ep:latency:expert_major unfused:nccl-ep:latency:expert_major}"
MOE_BENCH_ROUTINGS="${MOE_BENCH_ROUTINGS:-balanced zipf_skewed}"
MOE_BENCH_ARGS="${MOE_BENCH_ARGS:---tokens 128 --hidden 4096 --intermediate 4608 --experts-per-rank 16 --top-k 8 --graph layer --graph-batch 10 --check}"
MOE_BENCH_NP="${MOE_BENCH_NP:-${NUM_GPUS}}"
MOE_BENCH_PPN="${MOE_BENCH_PPN:-${NUM_GPUS}}"
MOE_BENCH_LOG_DIR="${MOE_BENCH_LOG_DIR:-/tmp/moe-benchmark}"
EP_VERSIONS_FILE="${EP_VERSIONS_FILE:-/tmp/ep-backend-versions.json}"
if [ -n "${MOE_BENCH_HOSTFILE:-}" ] && [ -z "${MASTER_ADDR:-}" ]; then
    echo "ERROR: MASTER_ADDR must be set when MOE_BENCH_HOSTFILE is used for multi-node runs" >&2
    exit 1
fi
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-51704}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

MPI_ARGS=(--allow-run-as-root --bind-to none -np "${MOE_BENCH_NP}")
if [ -n "${MOE_BENCH_HOSTFILE:-}" ]; then
    MPI_ARGS+=(-hostfile "${MOE_BENCH_HOSTFILE}" -npernode "${MOE_BENCH_PPN}")
fi
if [ -n "${MOE_BENCH_TCP_IF:-}" ]; then
    MPI_ARGS+=(-mca btl_tcp_if_include "${MOE_BENCH_TCP_IF}")
fi
for var in MASTER_ADDR MASTER_PORT NCCL_IB_DISABLE PATH LD_LIBRARY_PATH; do
    MPI_ARGS+=(-x "${var}")
done

mkdir -p "${MOE_BENCH_LOG_DIR}"
rm -f "${MOE_BENCH_LOG_DIR}"/moe-*.json "${MOE_BENCH_LOG_DIR}"/moe-*.log "${MOE_BENCH_LOG_DIR}"/moe-*.status
if [ -f "${EP_VERSIONS_FILE}" ]; then
    cp "${EP_VERSIONS_FILE}" "${MOE_BENCH_LOG_DIR}/versions.json"
fi

# Run outside the repository so Python imports the installed packages.
cd /tmp

# Include fused MegaMoE automatically when built into the installed package.
if python -c "from mscclpp_benchmark.moe_bench.backends import is_megamoe_available; raise SystemExit(0 if is_megamoe_available() else 1)" 2>/dev/null; then
    case " ${MOE_BENCH_CASES} " in
        *" megamoe:"*) ;;
        *) MOE_BENCH_CASES="${MOE_BENCH_CASES} megamoe:mxfp4:mxfp8" ;;
    esac
fi

failed=0
for routing in ${MOE_BENCH_ROUTINGS}; do
    for spec in ${MOE_BENCH_CASES}; do
        IFS=':' read -r kind a b c <<< "${spec}"
        slug="moe-${routing}-${spec//:/-}"
        json_out="${MOE_BENCH_LOG_DIR}/${slug}.json"
        log_out="${MOE_BENCH_LOG_DIR}/${slug}.log"
        case "${kind}" in
            unfused)
                case_args=(--backend unfused --comm "${a}" --comm-mode "${b}" --layout "${c}" --compute flashinfer)
                ;;
            megamoe)
                case_args=(--backend megamoe --weight-dtype "${a}" --activation-dtype "${b}")
                ;;
            *)
                echo "ERROR: unsupported case spec '${spec}'" >&2
                exit 2
                ;;
        esac
        echo "=== Unified MoE benchmark: case=${spec}, routing=${routing}, ranks=${MOE_BENCH_NP}"
        status=0
        # shellcheck disable=SC2086
        timeout -k 10 1800 mpirun "${MPI_ARGS[@]}" \
            python -m mscclpp_benchmark.moe_bench \
            "${case_args[@]}" --routing "${routing}" ${MOE_BENCH_ARGS} \
            --json-output "${json_out}" \
            2>&1 | tee "${log_out}" || status=$?
        echo "${status}" > "${MOE_BENCH_LOG_DIR}/${slug}.status"
        if [ "${status}" -ne 0 ]; then
            echo "ERROR: case=${spec} routing=${routing} failed with exit code ${status}" >&2
            failed=1
        fi
    done
done

echo
echo "=== Unified MoE benchmark summary"
SUMMARY_ARGS=("${MOE_BENCH_LOG_DIR}")
if [ -f "${MOE_BENCH_LOG_DIR}/versions.json" ]; then
    SUMMARY_ARGS+=(--versions-file "${MOE_BENCH_LOG_DIR}/versions.json")
fi
python -m mscclpp_benchmark.moe_bench.summarize "${SUMMARY_ARGS[@]}"

exit "${failed}"
