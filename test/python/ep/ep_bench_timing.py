# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Host-only validation and attribution of stream-ordered MRC CUDA activities."""

import math
import statistics


def timeline_union_span_us(events, phase, expected_iterations):
    """Compute exact per-iteration GPU timeline union span: max(end) - min(start).

    Overlapping kernels within an iteration (for example, 3-kernel PDL dispatch
    where D#2 waits at cudaGridDependencySynchronize while D#1 runs) are counted
    once by their wall-clock GPU union rather than double-counted by summing
    individual kernel durations. Returns None if per-activity start/end timestamps
    are unavailable or do not evenly partition into ``expected_iterations``.
    """
    if expected_iterations <= 0 or not events:
        return None
    matching = []
    for e in events:
        name = e.key.split("<", 1)[0].lower()
        if phase not in name:
            continue
        tr = getattr(e, "time_range", None)
        start = getattr(tr, "start", None) if tr is not None else None
        end = getattr(tr, "end", None) if tr is not None else None
        if start is None or end is None:
            return None
        start_f = float(start)
        end_f = float(end)
        if not (math.isfinite(start_f) and math.isfinite(end_f) and end_f > start_f):
            return None
        matching.append((start_f, end_f))
    if not matching or len(matching) % expected_iterations != 0:
        return None
    matching.sort(key=lambda interval: interval[0])
    per_iter = len(matching) // expected_iterations
    spans = []
    sums = []
    for it in range(expected_iterations):
        chunk = matching[it * per_iter : (it + 1) * per_iter]
        st = min(s for s, _ in chunk)
        en = max(e for _, e in chunk)
        spans.append(en - st)
        sums.append(sum(e - s for s, e in chunk))
    span_avg = statistics.fmean(spans)
    sum_avg = statistics.fmean(sums)
    return {
        "span_us": span_avg,
        "span_min_us": min(spans),
        "span_max_us": max(spans),
        "kernel_sum_us": sum_avg,
        "overlap_us": sum_avg - span_avg,
        "kernels_per_iter": per_iter,
    }


def staged_kernel_us(entries, phase):
    matching = [e for e in entries if phase in e.key.split("<", 1)[0].lower() and int(e.count) > 0]
    exchange = sum(int(e.count) for e in matching if f"{phase}gatewayexchangekernel" in e.key.lower())
    hierarchical = sum(int(e.count) for e in matching if f"hierarchical{phase}kernel" in e.key.lower())
    single_group = sum(int(e.count) for e in matching if f"hierarchical{phase}kernelsinglegroup" in e.key.lower())
    stream_kernel = sum(int(e.count) for e in matching if f"hierarchical{phase}kernelstream" in e.key.lower())
    finish = sum(int(e.count) for e in matching if f"{phase}gatewayfinishkernel" in e.key.lower())
    finalize = sum(int(e.count) for e in matching if f"{phase}finalizeandfinishkernel" in e.key.lower())
    if not (exchange or finish or finalize or stream_kernel > 0 or (phase == "combine" and single_group > 0)):
        return None
    iterations = exchange
    if phase == "dispatch":
        valid_baseline = exchange > 0 and hierarchical == 4 * exchange and finish == 0 and finalize == 0
        valid_fused = exchange > 0 and hierarchical == 2 * exchange and finish == 0 and finalize == 0
        # dispatch-stream: 1 stream hierarchical (exchange=0, finish=0, finalize=0).
        if exchange == 0 and finish == 0 and finalize == 0 and stream_kernel > 0 and stream_kernel == hierarchical:
            valid_direct_fused = True
            iterations = stream_kernel
        else:
            valid_direct_fused = False
    else:
        valid_baseline = exchange > 0 and hierarchical == 3 * exchange and finish == exchange and finalize == 0
        valid_fused = exchange > 0 and hierarchical == 2 * exchange and finish == 0 and finalize in (0, exchange)
        # direct-fused + FUSED=0: 3 hierarchical + 1 finish (exchange=0);
        # direct-fused + FUSED=1: 2 single-group hierarchical (exchange=0, finish=0, finalize=0);
        # combine-stream + FUSED=1: 1 stream hierarchical (exchange=0, finish=0, finalize=0).
        if exchange == 0 and finish > 0 and hierarchical == 3 * finish and finalize == 0:
            valid_direct_fused = True
            iterations = finish
        elif (
            exchange == 0
            and finish == 0
            and finalize == 0
            and single_group > 0
            and single_group == hierarchical
            and single_group % 2 == 0
        ):
            valid_direct_fused = True
            iterations = single_group // 2
        elif exchange == 0 and finish == 0 and finalize == 0 and stream_kernel > 0 and stream_kernel == hierarchical:
            valid_direct_fused = True
            iterations = stream_kernel
        else:
            valid_direct_fused = False
    if not (valid_baseline or valid_fused or valid_direct_fused):
        raise RuntimeError(
            f"Incomplete staged {phase} CUDA capture: workers={hierarchical}, exchange={exchange}, "
            f"finish={finish}, finalize={finalize}"
        )
    total = sum(float(e.self_device_time_total) for e in matching) / iterations
    if not math.isfinite(total) or total <= 0:
        raise RuntimeError(f"Invalid staged {phase} CUDA duration")
    return total


def parse_mrc_stage_timings(events, phase, expected_iterations):
    """Attribute ordered, individual CUDA activities; never CPU correlation times.

    Stages reuse one worker kernel, so key_averages alone cannot distinguish
    pack/control/forward/metadata or the two reductions. Supports the 5-stage
    baseline MRC layout, fused MRC layouts (3-stage dispatch, 2/3/4-stage
    combine), and 1-stage streaming dispatch/combine layouts.
    """
    worker = f"hierarchical{phase}kernel"
    exchange = f"{phase}gatewayexchangekernel"
    finish = f"{phase}gatewayfinishkernel"
    finalize = f"{phase}finalizeandfinishkernel"
    matching = [
        e
        for e in events
        if any(name in e.key.split("<", 1)[0].lower() for name in (worker, exchange, finish, finalize))
    ]
    matching.sort(key=lambda e: e.time_range.start)
    if expected_iterations <= 0:
        raise RuntimeError(f"Invalid expected_iterations for staged {phase}: {expected_iterations}")
    has_finalize = any(finalize in e.key.split("<", 1)[0].lower() for e in matching)
    if phase == "dispatch" and len(matching) == expected_iterations * 3 and not has_finalize:
        names = (worker, exchange, worker)
        labels = ("pack_control", "exchange", "forward_metadata")
        concurrent_mid = False
    elif (
        phase == "dispatch"
        and len(matching) == expected_iterations
        and not has_finalize
        and all("hierarchicaldispatchkernelstream" in e.key.split("<", 1)[0].lower() for e in matching)
    ):
        names = ("hierarchicaldispatchkernelstream",)
        labels = ("stream_dispatch",)
        concurrent_mid = False
    elif (
        phase == "combine"
        and len(matching) == expected_iterations
        and not has_finalize
        and all("hierarchicalcombinekernelstream" in e.key.split("<", 1)[0].lower() for e in matching)
    ):
        names = ("hierarchicalcombinekernelstream",)
        labels = ("stream_combine",)
        concurrent_mid = False
    elif phase == "combine" and len(matching) == expected_iterations * 2 and not has_finalize:
        names = (worker, worker)
        labels = ("control_remote_reduce", "exchange_local_finish")
        concurrent_mid = False
    elif phase == "combine" and len(matching) == expected_iterations * 3 and not has_finalize:
        names = (worker, exchange, worker)
        labels = ("control_remote_reduce", "exchange", "local_finish")
        concurrent_mid = False
    elif phase == "combine" and len(matching) == expected_iterations * 4 and not has_finalize:
        names = (worker, worker, worker, finish)
        labels = ("control", "remote_reduce", "exchange_local_reduce", "finish")
        concurrent_mid = False
    elif phase == "combine" and len(matching) == expected_iterations * 4 and has_finalize:
        names = (worker, exchange, worker, finalize)
        labels = ("control_remote_reduce", "exchange", "local_reduce_pre", "finalize_finish")
        concurrent_mid = True
    elif len(matching) == expected_iterations * 5 and not has_finalize:
        names = (worker, worker, exchange, worker, worker if phase == "dispatch" else finish)
        labels = (
            ("pack", "control", "exchange", "forward", "metadata")
            if phase == "dispatch"
            else ("control", "remote_reduce", "exchange", "local_reduce", "finish")
        )
        concurrent_mid = False
    else:
        raise RuntimeError(
            f"Incomplete staged {phase} CUDA capture: expected {expected_iterations * 5} activities, got {len(matching)}"
        )

    times = {label: [] for label in labels}
    per_iter = len(names)
    for iteration in range(expected_iterations):
        chunk = matching[iteration * per_iter : (iteration + 1) * per_iter]
        if concurrent_mid:
            # Stage 0 is control_remote_reduce, stage 3 is finalize_finish;
            # stages 1 & 2 are concurrent exchange and local_reduce_pre in either start order.
            k0 = chunk[0].key.split("<", 1)[0].lower()
            k1 = chunk[1].key.split("<", 1)[0].lower()
            k2 = chunk[2].key.split("<", 1)[0].lower()
            k3 = chunk[3].key.split("<", 1)[0].lower()
            if worker not in k0 or finalize not in k3:
                raise RuntimeError(
                    f"Invalid fused {phase} CUDA activity in iteration {iteration}: {[e.key for e in chunk]}"
                )
            if exchange in k1 and worker in k2:
                ordered = (chunk[0], chunk[1], chunk[2], chunk[3])
            elif worker in k1 and exchange in k2:
                ordered = (chunk[0], chunk[2], chunk[1], chunk[3])
            else:
                raise RuntimeError(
                    f"Invalid fused {phase} concurrent activities in iteration {iteration}: {[e.key for e in chunk]}"
                )
            for label, event in zip(labels, ordered):
                duration = float(event.self_device_time_total)
                if not math.isfinite(duration) or duration <= 0:
                    raise RuntimeError(f"Invalid staged {phase} CUDA duration: {event.key}")
                times[label].append(duration)
        else:
            for slot, event in enumerate(chunk):
                index = iteration * per_iter + slot
                duration = float(event.self_device_time_total)
                if names[slot] not in event.key.split("<", 1)[0].lower() or not math.isfinite(duration) or duration <= 0:
                    raise RuntimeError(f"Invalid staged {phase} CUDA activity at index {index}: {event.key}")
                times[labels[slot]].append(duration)
    result = {
        "phase": phase,
        "iterations": expected_iterations,
        "capture_complete": True,
        "expected_activities": expected_iterations * per_iter,
        "observed_activities": len(matching),
        "stage_launch_counts": {label: len(values) for label, values in times.items()},
        "stages_us": {
            label: {"avg": statistics.fmean(values), "min": min(values), "max": max(values)}
            for label, values in times.items()
        },
    }
    span_info = timeline_union_span_us(matching, phase, expected_iterations)
    if span_info is not None:
        result["timeline_span_us"] = {
            "avg": span_info["span_us"],
            "min": span_info["span_min_us"],
            "max": span_info["span_max_us"],
        }
        result["overlap_us"] = span_info["overlap_us"]
    return result
