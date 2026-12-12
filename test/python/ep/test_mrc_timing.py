# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import unittest
from types import SimpleNamespace

from ep_bench_timing import parse_mrc_stage_timings, staged_kernel_us


def event(name, count=1, duration=10, start=0):
    return SimpleNamespace(
        key=name, count=count, self_device_time_total=duration, time_range=SimpleNamespace(start=start)
    )


def trace(phase, iterations=2):
    worker = f"hierarchical{phase.title()}Kernel<DispatchLayout::RANK_MAJOR>"
    names = [worker, worker, f"{phase}GatewayExchangeKernel", worker]
    names.append(worker if phase == "dispatch" else "combineGatewayFinishKernel")
    return [
        event(name, duration=10 * (slot + 1) + iteration, start=iteration * 1000 + slot * 100)
        for iteration in range(iterations)
        for slot, name in enumerate(names)
    ]


class MrcTimingTest(unittest.TestCase):
    def test_stage_attribution_uses_order_not_template_phase_words(self):
        for phase in ("dispatch", "combine"):
            events = trace(phase)
            events.reverse()  # profiler iteration order need not be chronological
            result = parse_mrc_stage_timings(events, phase, 2)
            self.assertTrue(result["capture_complete"])
            self.assertEqual(result["iterations"], 2)
            self.assertEqual(result["expected_activities"], result["observed_activities"])
            self.assertEqual(result["observed_activities"], 10)
            self.assertTrue(all(count == 2 for count in result["stage_launch_counts"].values()))
            self.assertEqual(result["stages_us"]["exchange"], {"avg": 30.5, "min": 30, "max": 31})
            self.assertEqual(sum(stage["avg"] for stage in result["stages_us"].values()), 152.5)

    def test_missing_extra_or_reordered_stage_and_whole_iteration_are_rejected(self):
        for phase in ("dispatch", "combine"):
            for drop in range(5):
                with self.subTest(phase=phase, drop=drop), self.assertRaises(RuntimeError):
                    events = trace(phase)
                    del events[drop]
                    parse_mrc_stage_timings(events, phase, 2)
            for events in ([], trace(phase, 1), trace(phase, 3)):
                with self.assertRaises(RuntimeError):
                    parse_mrc_stage_timings(events, phase, 2)
            events = trace(phase)
            events[1].key, events[2].key = events[2].key, events[1].key
            with self.assertRaises(RuntimeError):
                parse_mrc_stage_timings(events, phase, 2)

    def test_invalid_cuda_durations_are_rejected(self):
        for duration in (0, -1, float("nan"), float("inf")):
            events = trace("combine")
            events[0].self_device_time_total = duration
            with self.assertRaises(RuntimeError):
                parse_mrc_stage_timings(events, "combine", 2)

    def test_aggregate_capture_requires_every_worker_and_finish_launch(self):
        for phase, workers in (("dispatch", 4), ("combine", 3)):
            entries = [
                event(f"hierarchical{phase}Kernel", count=workers * 5, duration=workers * 50),
                event(f"{phase}GatewayExchangeKernel", count=5, duration=100),
            ]
            if phase == "combine":
                entries.append(event("combineGatewayFinishKernel", count=5, duration=25))
            self.assertEqual(staged_kernel_us(entries, phase), 60 if phase == "dispatch" else 55)
            entries[0].count -= 1
            with self.assertRaises(RuntimeError):
                staged_kernel_us(entries, phase)
        with self.assertRaises(RuntimeError):
            staged_kernel_us([event("combineGatewayFinishKernel")], "combine")
        for duration in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(RuntimeError):
                staged_kernel_us(
                    [
                        event("hierarchicalDispatchKernel", 4, duration),
                        event("dispatchGatewayExchangeKernel", 1, duration),
                    ],
                    "dispatch",
                )

    def test_nonstaged_hierarchical_and_native_paths_are_unchanged(self):
        for name in ("dispatchKernel", "hierarchicalDispatchKernel"):
            self.assertIsNone(staged_kernel_us([event(name)], "dispatch"))
        self.assertIsNone(staged_kernel_us([event("combineKernel<DispatchLayout::RANK_MAJOR>")], "dispatch"))


if __name__ == "__main__":
    unittest.main()
