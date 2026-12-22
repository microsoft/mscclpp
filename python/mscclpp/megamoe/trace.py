# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Export MegaMoE device trace buffers to Perfetto / Chrome Trace JSON."""

import ctypes
import gzip
import json
from pathlib import Path

import numpy as np

# Must match `enum class KernelTracePhase` in `src/ext/megamoe/include/megamoe_trace.cuh`.
TRACE_PHASES = (
    "Routing",
    "Dispatch",
    "TokenReady",
    "LoadFc1",
    "LoadFc2",
    "LoadAcquire",
    "TmaIssue",
    "MmaFc1",
    "MmaFc2",
    "MmaInputWait",
    "AccumulatorFree",
    "MmaIssue",
    "EpilogueReady",
    "ActivationQuantize",
    "Fc2Store",
    "OutputJoin",
    "Combine",
    "StageRelease",
    "InputReadyAtEntry",
    "TransformFc1",
    "TransformFc2",
    "Activation",
    "Fc1Store",
    "HelperRows",
)

TRACE_CTAS = 2
TRACE_WARPS_PER_CTA = 16
TRACE_TRACKS = TRACE_CTAS * TRACE_WARPS_PER_CTA
TRACE_CAPACITY = 8192
TOTAL_FLAG = 0x80000000
COUNT_FLAG = 0x20000000
EVENT_DTYPE = np.dtype([("ts", "<u8"), ("code", "<u4"), ("payload", "<i4")])


def _find_loaded_megamoe_library():
    for line in Path("/proc/self/maps").read_text().splitlines():
        if "/" in line and Path(line.split()[-1]).name.startswith("libmscclpp_megamoe.so"):
            return line.split()[-1]
    raise RuntimeError("libmscclpp_megamoe.so is not loaded; construct MegaMoE or pass lib_path explicitly")


class TraceRecorder:
    """Thin ctypes handle to `mscclpp_megamoe_{w4,w8}_trace_{reset,copy}`."""

    def __init__(self, lib_path=None, *, kernel_kind="w4"):
        if kernel_kind not in ("w4", "w8"):
            raise ValueError("kernel_kind must be 'w4' or 'w8'")
        path = str(lib_path) if lib_path else _find_loaded_megamoe_library()
        lib = ctypes.CDLL(path)
        reset_name = f"mscclpp_megamoe_{kernel_kind}_trace_reset"
        copy_name = f"mscclpp_megamoe_{kernel_kind}_trace_copy"
        if not hasattr(lib, reset_name) or not hasattr(lib, copy_name):
            raise RuntimeError(
                f"{path} was built without trace symbols ({reset_name}); "
                "rebuild with -DMSCCLPP_MEGAMOE_TRACE=1 (or =2)"
            )
        self._reset = getattr(lib, reset_name)
        self._reset.restype = ctypes.c_int
        self._copy = getattr(lib, copy_name)
        self._copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        self._copy.restype = ctypes.c_int

    def reset(self):
        err = self._reset()
        if err != 0:
            raise RuntimeError(f"megamoe trace reset failed with cudaError {err}")

    def read(self):
        events = np.zeros((TRACE_TRACKS, TRACE_CAPACITY), dtype=EVENT_DTYPE)
        counts = np.zeros((TRACE_TRACKS,), dtype=np.uint32)
        err = self._copy(events.ctypes.data, events.nbytes, counts.ctypes.data, counts.nbytes)
        if err != 0:
            raise RuntimeError(f"megamoe trace copy failed with cudaError {err}")
        return events, counts


def warp_role_name(
    warp_idx, *, kernel_kind="w4", epilogue_warps=4, load_warps=2, dispatch_warps=4, num_warps=16, remote_racks=0, cta=0
):
    if kernel_kind == "w8":
        if warp_idx < 4:
            return f"Epilogue {warp_idx}"
        if warp_idx == 4:
            return "MMA"
        if warp_idx == 5:
            return "LoadWeight"
        if warp_idx == 6:
            return "LoadActivation"
        if 8 <= warp_idx < 12:
            return f"Dispatch {warp_idx - 8}"
        if 12 <= warp_idx < 16:
            return f"Transform {warp_idx - 12}"
        return f"Idle {warp_idx}"

    if warp_idx < epilogue_warps:
        return f"Epilogue {warp_idx}"
    if warp_idx == epilogue_warps:
        return "MMA"
    if warp_idx == epilogue_warps + 1:
        return "Load" if load_warps == 1 else "LoadWeight"
    if load_warps == 2 and warp_idx == epilogue_warps + 2:
        return "LoadActivation"
    dispatch_begin = epilogue_warps + 4
    dispatch_end = dispatch_begin + dispatch_warps
    if dispatch_begin <= warp_idx < dispatch_end:
        return f"Dispatch {warp_idx - dispatch_begin}"
    if dispatch_end <= warp_idx < num_warps:
        if remote_racks:
            return "NetAgent" if warp_idx == dispatch_end and cta < remote_racks else f"Idle {warp_idx}"
        return f"OutputOffload {warp_idx - dispatch_end}"
    return f"Idle {warp_idx}"


def _phase_name(phase_id):
    return TRACE_PHASES[phase_id] if 0 <= phase_id < len(TRACE_PHASES) else f"Phase{phase_id}"


def _min_slice_timestamp_ns(events, counts):
    minimum = None
    for track in range(len(counts)):
        n = min(int(counts[track]), events.shape[1])
        if n == 0:
            continue
        codes = events[track, :n]["code"]
        mask = (codes & (TOTAL_FLAG | COUNT_FLAG)) == 0
        if np.any(mask):
            ts = int(events[track, :n]["ts"][mask].min())
            minimum = ts if minimum is None else min(minimum, ts)
    return 0 if minimum is None else minimum


def to_perfetto_events(
    events,
    counts,
    *,
    rank=0,
    kernel_kind="w4",
    epilogue_warps=4,
    load_warps=2,
    dispatch_warps=4,
    num_warps=16,
    base_ts_ns=None,
    remote_racks=0,
):
    """Convert raw `(events, counts)` from one rank into Chrome/Perfetto trace events."""
    if base_ts_ns is None:
        base_ts_ns = _min_slice_timestamp_ns(events, counts)

    out = []
    for cta in range(TRACE_CTAS):
        pid = rank * TRACE_CTAS + cta
        out.append(
            {"ph": "M", "pid": pid, "tid": 0, "name": "process_name", "args": {"name": f"Rank {rank} CTA {cta}"}}
        )
        out.append({"ph": "M", "pid": pid, "tid": 0, "name": "process_sort_index", "args": {"sort_index": pid}})
        for warp in range(TRACE_WARPS_PER_CTA):
            track = cta * TRACE_WARPS_PER_CTA + warp
            raw_count = int(counts[track])
            n = min(raw_count, events.shape[1])
            if n == 0:
                continue
            role = warp_role_name(
                warp,
                kernel_kind=kernel_kind,
                epilogue_warps=epilogue_warps,
                load_warps=load_warps,
                dispatch_warps=dispatch_warps,
                num_warps=num_warps,
                remote_racks=remote_racks,
                cta=cta,
            )
            out.append(
                {"ph": "M", "pid": pid, "tid": warp, "name": "thread_name", "args": {"name": f"W{warp:02d} {role}"}}
            )
            out.append({"ph": "M", "pid": pid, "tid": warp, "name": "thread_sort_index", "args": {"sort_index": warp}})

            stack = []
            for idx in range(n):
                ts = int(events[track, idx]["ts"])
                code = int(events[track, idx]["code"])
                payload = int(events[track, idx]["payload"])

                if code & TOTAL_FLAG:
                    name = _phase_name(code & ~(TOTAL_FLAG | COUNT_FLAG))
                    if stack:
                        totals = stack[-1]["totals"]
                        prev_ns, prev_cnt = totals.get(name, (0, 0))
                        totals[name] = (prev_ns + ts, prev_cnt + payload)
                    continue
                if code & COUNT_FLAG:
                    name = _phase_name(code & ~(TOTAL_FLAG | COUNT_FLAG))
                    if stack:
                        cnts = stack[-1]["counts"]
                        prev_ready, prev_att = cnts.get(name, (0, 0))
                        cnts[name] = (prev_ready + ts, prev_att + payload)
                    continue

                phase_id = code >> 1
                is_end = (code & 1) != 0
                name = _phase_name(phase_id)
                if not is_end:
                    args = {"payload": payload} if payload != 0 else {}
                    stack.append({"name": name, "ts_ns": ts, "args": args, "totals": {}, "counts": {}})
                else:
                    match = next((i for i in range(len(stack) - 1, -1, -1) if stack[i]["name"] == name), None)
                    if match is None:
                        continue
                    entry = stack.pop(match)
                    del stack[match:]
                    args = entry["args"]
                    for stat_name, (total_ns, stat_cnt) in entry["totals"].items():
                        args[f"{stat_name}_us"] = round(total_ns / 1000.0, 3)
                        args[f"{stat_name}_count"] = stat_cnt
                    for stat_name, (ready, attempts) in entry["counts"].items():
                        args[stat_name] = f"{ready}/{attempts}"
                        if attempts > 0:
                            args[f"{stat_name}_pct"] = round(100.0 * ready / attempts, 1)
                    dur_ns = max(0, ts - entry["ts_ns"])
                    out.append(
                        {
                            "ph": "X",
                            "name": name,
                            "cat": role.split()[0],
                            "pid": pid,
                            "tid": warp,
                            "ts": round((entry["ts_ns"] - base_ts_ns) / 1000.0, 3),
                            "dur": round(dur_ns / 1000.0, 3),
                            "args": args,
                        }
                    )
    return out


def to_perfetto_trace(events, counts, **kwargs):
    return {"displayTimeUnit": "ns", "traceEvents": to_perfetto_events(events, counts, **kwargs)}


def merge_perfetto_traces(rank_event_lists):
    merged = []
    for evs in rank_event_lists:
        merged.extend(evs)
    return {"displayTimeUnit": "ns", "traceEvents": merged}


def write_perfetto_trace(trace, output_path):
    """Write Perfetto JSON (or gzip-compressed `.json.gz`) readable directly at ui.perfetto.dev."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(trace, separators=(",", ":"))
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(payload)
    else:
        path.write_text(payload, encoding="utf-8")
    return path
