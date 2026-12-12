# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Host-only validation and attribution of stream-ordered MRC CUDA activities."""

import math
import statistics


def staged_kernel_us(entries, phase):
    matching = [e for e in entries if phase in e.key.split("<", 1)[0].lower() and int(e.count) > 0]
    exchange = sum(int(e.count) for e in matching if f"{phase}gatewayexchangekernel" in e.key.lower())
    hierarchical = sum(int(e.count) for e in matching if f"hierarchical{phase}kernel" in e.key.lower())
    finish = sum(int(e.count) for e in matching if f"{phase}gatewayfinishkernel" in e.key.lower())
    if not (exchange or finish):
        return None
    expected = 4 if phase == "dispatch" else 3
    if exchange == 0 or hierarchical != expected * exchange or finish != (exchange if phase == "combine" else 0):
        raise RuntimeError(
            f"Incomplete staged {phase} CUDA capture: workers={hierarchical}, exchange={exchange}, finish={finish}"
        )
    total = sum(float(e.self_device_time_total) for e in matching) / exchange
    if not math.isfinite(total) or total <= 0:
        raise RuntimeError(f"Invalid staged {phase} CUDA duration")
    return total


def parse_mrc_stage_timings(events, phase, expected_iterations):
    """Attribute ordered, individual CUDA activities; never CPU correlation times.

    Stages reuse one worker kernel, so key_averages alone cannot distinguish
    pack/control/forward/metadata or the two reductions.
    """
    worker = f"hierarchical{phase}kernel"
    exchange = f"{phase}gatewayexchangekernel"
    finish = f"{phase}gatewayfinishkernel"
    names = (worker, worker, exchange, worker, worker if phase == "dispatch" else finish)
    labels = (
        ("pack", "control", "exchange", "forward", "metadata")
        if phase == "dispatch"
        else ("control", "remote_reduce", "exchange", "local_reduce", "finish")
    )
    matching = [e for e in events if any(name in e.key.split("<", 1)[0].lower() for name in (worker, exchange, finish))]
    matching.sort(key=lambda e: e.time_range.start)
    if expected_iterations <= 0 or len(matching) != expected_iterations * len(names):
        raise RuntimeError(
            f"Incomplete staged {phase} CUDA capture: expected {expected_iterations * 5} activities, got {len(matching)}"
        )
    times = {label: [] for label in labels}
    for index, event in enumerate(matching):
        slot = index % len(names)
        duration = float(event.self_device_time_total)
        if names[slot] not in event.key.split("<", 1)[0].lower() or not math.isfinite(duration) or duration <= 0:
            raise RuntimeError(f"Invalid staged {phase} CUDA activity at index {index}: {event.key}")
        times[labels[slot]].append(duration)
    return {
        "phase": phase,
        "iterations": expected_iterations,
        "capture_complete": True,
        "expected_activities": expected_iterations * len(names),
        "observed_activities": len(matching),
        "stage_launch_counts": {label: len(values) for label, values in times.items()},
        "stages_us": {
            label: {"avg": statistics.fmean(values), "min": min(values), "max": max(values)}
            for label, values in times.items()
        },
    }
