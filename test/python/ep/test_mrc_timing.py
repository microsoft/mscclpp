# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import unittest
from types import SimpleNamespace

from ep_bench_timing import parse_mrc_stage_timings, staged_kernel_us, timeline_union_span_us


def event(name, count=1, duration=10, start=0, end=None):
    tr = SimpleNamespace(start=start) if end is None else SimpleNamespace(start=start, end=end)
    return SimpleNamespace(key=name, count=count, self_device_time_total=duration, time_range=tr)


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

    def test_fused_dispatch_and_combine_attribution(self):
        # Fused dispatch: 3 stages (pack_control, exchange, forward_metadata)
        worker_d = "hierarchicalDispatchKernelMrc<7168, BF16, 0>"
        events_d = [
            event(worker_d, duration=12, start=100),
            event("dispatchGatewayExchangeKernel", duration=80, start=120),
            event(worker_d, duration=14, start=210),
            event(worker_d, duration=10, start=1100),
            event("dispatchGatewayExchangeKernel", duration=82, start=1120),
            event(worker_d, duration=16, start=1210),
        ]
        res_d = parse_mrc_stage_timings(events_d, "dispatch", 2)
        self.assertEqual(res_d["observed_activities"], 6)
        self.assertEqual(res_d["stages_us"]["pack_control"]["avg"], 11.0)
        self.assertEqual(res_d["stages_us"]["exchange"]["avg"], 81.0)
        self.assertEqual(res_d["stages_us"]["forward_metadata"]["avg"], 15.0)
        self.assertEqual(
            staged_kernel_us(
                [event(worker_d, count=4, duration=52), event("dispatchGatewayExchangeKernel", count=2, duration=162)],
                "dispatch",
            ),
            107.0,
        )

        # Fused combine v2: 3 stages (control_remote_reduce, exchange, local_finish)
        worker_c_sg = "hierarchicalCombineKernelSingleGroup<RANK_LOCAL_REDUCE, 7168>"
        events_c_v2 = [
            event(worker_c_sg, duration=15, start=100),
            event("combineGatewayExchangeKernel", duration=66, start=120),
            event(worker_c_sg, duration=12, start=200),
            event(worker_c_sg, duration=13, start=1100),
            event("combineGatewayExchangeKernel", duration=64, start=1120),
            event(worker_c_sg, duration=10, start=1200),
        ]
        res_c_v2 = parse_mrc_stage_timings(events_c_v2, "combine", 2)
        self.assertEqual(res_c_v2["observed_activities"], 6)
        self.assertEqual(res_c_v2["stages_us"]["control_remote_reduce"]["avg"], 14.0)
        self.assertEqual(res_c_v2["stages_us"]["exchange"]["avg"], 65.0)
        self.assertEqual(res_c_v2["stages_us"]["local_finish"]["avg"], 11.0)
        self.assertEqual(
            staged_kernel_us(
                [
                    event(worker_c_sg, count=4, duration=50),
                    event("combineGatewayExchangeKernel", count=2, duration=130),
                ],
                "combine",
            ),
            90.0,
        )

        # direct-fused + FUSED=0 (4-stage combine: control, remote_reduce, exchange_local_reduce, finish)
        worker_c = "hierarchicalCombineKernel<RANK_LOCAL_REDUCE, 7168>"
        self.assertEqual(
            staged_kernel_us(
                [
                    event(worker_c, count=6, duration=192),
                    event("combineGatewayFinishKernel", count=2, duration=18),
                ],
                "combine",
            ),
            105.0,
        )
        events_df0 = [
            event(worker_c, duration=10, start=10),
            event(worker_c, duration=18, start=25),
            event(worker_c, duration=68, start=50),
            event("combineGatewayFinishKernel", duration=9, start=125),
        ]
        res_df0 = parse_mrc_stage_timings(events_df0, "combine", 1)
        self.assertEqual(res_df0["stages_us"]["exchange_local_reduce"]["avg"], 68.0)
        self.assertEqual(res_df0["stages_us"]["finish"]["avg"], 9.0)

        # direct-fused + FUSED=1 (2-stage single-group combine: control_remote_reduce, exchange_local_finish)
        self.assertEqual(
            staged_kernel_us(
                [
                    event(worker_c_sg, count=4, duration=144),
                ],
                "combine",
            ),
            72.0,
        )
        events_df1 = [
            event(worker_c_sg, duration=12, start=10),
            event(worker_c_sg, duration=60, start=25),
        ]
        res_df1 = parse_mrc_stage_timings(events_df1, "combine", 1)
        self.assertEqual(res_df1["stages_us"]["control_remote_reduce"]["avg"], 12.0)
        self.assertEqual(res_df1["stages_us"]["exchange_local_finish"]["avg"], 60.0)

        # dispatch-stream (1-stage pipelined streaming dispatch: stream_dispatch)
        worker_d_stream = "hierarchicalDispatchKernelStream<7168, BF16, 0>"
        self.assertEqual(
            staged_kernel_us(
                [
                    event(worker_d_stream, count=2, duration=118),
                ],
                "dispatch",
            ),
            59.0,
        )
        events_d_stream = [
            event(worker_d_stream, duration=57, start=10),
            event(worker_d_stream, duration=61, start=100),
        ]
        res_d_stream = parse_mrc_stage_timings(events_d_stream, "dispatch", 2)
        self.assertEqual(res_d_stream["observed_activities"], 2)
        self.assertEqual(res_d_stream["stage_launch_counts"], {"stream_dispatch": 2})
        self.assertEqual(res_d_stream["stages_us"]["stream_dispatch"], {"avg": 59.0, "min": 57, "max": 61})
        with self.assertRaises(RuntimeError):
            staged_kernel_us(
                [
                    event(worker_d_stream, count=1, duration=57),
                    event(worker_d, count=1, duration=12),
                ],
                "dispatch",
            )
        with self.assertRaises(RuntimeError):
            parse_mrc_stage_timings([event(worker_d_stream, duration=57, start=10), event(worker_d, duration=12, start=100)], "dispatch", 2)

        # combine-stream + FUSED=1 (1-stage pipelined streaming combine: stream_combine)
        worker_c_stream = "hierarchicalCombineKernelStream<RANK_LOCAL_REDUCE, 7168>"
        self.assertEqual(
            staged_kernel_us(
                [
                    event(worker_c_stream, count=2, duration=132),
                ],
                "combine",
            ),
            66.0,
        )
        events_stream = [
            event(worker_c_stream, duration=64, start=10),
            event(worker_c_stream, duration=68, start=100),
        ]
        res_stream = parse_mrc_stage_timings(events_stream, "combine", 2)
        self.assertEqual(res_stream["observed_activities"], 2)
        self.assertEqual(res_stream["stages_us"]["stream_combine"]["avg"], 66.0)

        # Legacy fused combine v1: 4 stages with concurrent exchange & local_reduce_pre in either start order
        worker_c = "hierarchicalCombineKernel<DispatchLayout::RANK_MAJOR>"
        finalize_c = "combineFinalizeAndFinishKernel<7168>"
        events_c = [
            event(worker_c, duration=16, start=100),
            event("combineGatewayExchangeKernel", duration=90, start=120),
            event(worker_c, duration=18, start=121),
            event(finalize_c, duration=4, start=220),
            event(worker_c, duration=14, start=1100),
            event(worker_c, duration=20, start=1119),
            event("combineGatewayExchangeKernel", duration=92, start=1120),
            event(finalize_c, duration=6, start=1220),
        ]
        res_c = parse_mrc_stage_timings(events_c, "combine", 2)
        self.assertEqual(res_c["observed_activities"], 8)
        self.assertEqual(res_c["stages_us"]["control_remote_reduce"]["avg"], 15.0)
        self.assertEqual(res_c["stages_us"]["exchange"]["avg"], 91.0)
        self.assertEqual(res_c["stages_us"]["local_reduce_pre"]["avg"], 19.0)
        self.assertEqual(res_c["stages_us"]["finalize_finish"]["avg"], 5.0)
        self.assertEqual(
            staged_kernel_us(
                [
                    event(worker_c, count=4, duration=68),
                    event("combineGatewayExchangeKernel", count=2, duration=182),
                    event(finalize_c, count=2, duration=10),
                ],
                "combine",
            ),
            130.0,
        )

    def test_timeline_union_span_eliminates_pdl_double_counting(self):
        # 3-kernel PDL dispatch across 2 iterations:
        # Iter 0: D#0 [100, 112] (12), D#1 [108, 138] (30), D#2 [110, 150] (40)
        #   sum = 82, exact union span = 150 - 100 = 50, overlap = 32
        # Iter 1: D#0 [200, 214] (14), D#1 [210, 240] (30), D#2 [212, 254] (42)
        #   sum = 86, exact union span = 254 - 200 = 54, overlap = 32
        worker = "hierarchicalDispatchKernelMrc<7168, BF16, 0>"
        events = [
            event(worker, duration=12, start=100, end=112),
            event("dispatchGatewayExchangeKernel", duration=30, start=108, end=138),
            event(worker, duration=40, start=110, end=150),
            event(worker, duration=14, start=200, end=214),
            event("dispatchGatewayExchangeKernel", duration=30, start=210, end=240),
            event(worker, duration=42, start=212, end=254),
        ]
        info = timeline_union_span_us(events, "dispatch", 2)
        self.assertIsNotNone(info)
        self.assertEqual(info["kernels_per_iter"], 3)
        self.assertAlmostEqual(info["span_us"], 52.0)
        self.assertAlmostEqual(info["span_min_us"], 50.0)
        self.assertAlmostEqual(info["span_max_us"], 54.0)
        self.assertAlmostEqual(info["kernel_sum_us"], 84.0)
        self.assertAlmostEqual(info["overlap_us"], 32.0)

        stage_rep = parse_mrc_stage_timings(events, "dispatch", 2)
        self.assertAlmostEqual(stage_rep["timeline_span_us"]["avg"], 52.0)
        self.assertAlmostEqual(stage_rep["overlap_us"], 32.0)

        # Missing end timestamp gracefully returns None
        self.assertIsNone(timeline_union_span_us([event(worker, duration=10, start=100)], "dispatch", 1))
        # Mismatched iteration count returns None
        self.assertIsNone(timeline_union_span_us(events[:5], "dispatch", 2))


if __name__ == "__main__":
    unittest.main()
