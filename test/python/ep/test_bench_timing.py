# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from ep_bench_mscclpp import _stage_rank_major_validation, parse_kineto_kernels
from run_ep_bench_python import torch_profiler_kernel_us


def event(name, launches, total_us):
    return SimpleNamespace(
        key=name, count=launches, self_device_time_total=total_us, device_type=torch.autograd.DeviceType.CUDA
    )


class BenchTimingTest(unittest.TestCase):
    def test_rank_major_validation_preserves_rank_token_axes_and_masks_padding(self):
        tokens = torch.tensor(
            [
                [[2, 4], [6, 8], [float("nan"), float("nan")]],
                [[10, 12], [float("nan"), float("nan")], [float("nan"), float("nan")]],
            ],
            dtype=torch.bfloat16,
        )
        weights = torch.tensor(
            [
                [[0.25, 0.5], [1, 0], [float("nan"), float("nan")]],
                [[0.5, 0.25], [float("nan"), float("nan")], [float("nan"), float("nan")]],
            ]
        )
        expected_reduced = [[[1.5, 3], [6, 8], [0, 0]], [[7.5, 9], [0, 0], [0, 0]]]
        expected_direct = [
            [[[2, 4], [2, 4]], [[6, 8], [0, 0]], [[0, 0], [0, 0]]],
            [[[10, 12], [10, 12]], [[0, 0], [0, 0]], [[0, 0], [0, 0]]],
        ]
        for direct_send, expected in ((False, expected_reduced), (True, expected_direct)):
            with self.subTest(direct_send=direct_send):
                expected = torch.tensor(expected, dtype=torch.bfloat16)
                output = SimpleNamespace(
                    tokens=tokens,
                    weights=weights,
                    quant=None,
                    layout=SimpleNamespace(num_tokens_per_rank=torch.tensor([2, 1])),
                    combine_input_buffer=torch.empty_like(expected),
                )
                actual = _stage_rank_major_validation(output, direct_send=direct_send)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def run_separate_pass(self, single_use, strict_pairs=False):
        dispatched = []
        combined = []
        pending = None

        def dispatch():
            nonlocal pending
            if strict_pairs:
                self.assertIsNone(pending, "dispatch started before the previous pair completed")
            handle = object()
            dispatched.append(handle)
            pending = handle
            return handle

        def combine(handle):
            nonlocal pending
            if single_use:
                self.assertNotIn(handle, combined, "combine reused a consumed dispatch handle")
            if strict_pairs:
                self.assertIs(handle, pending)
            combined.append(handle)
            pending = None

        cpu_event = event("dispatch_wrapper", 1, 999)
        cpu_event.device_type = torch.autograd.DeviceType.CPU
        profiler = MagicMock()
        profiler.__enter__.return_value.key_averages.return_value = [
            cpu_event,
            event("dispatchKernel<7168>", 1, 20),
            event("combineKernel<DispatchLayout::EXPERT_MAJOR>", 1, 40),
        ]
        with (
            patch.dict(os.environ, {"EP_KINETO_SEPARATE": "1"}),
            patch("torch.ones"),
            patch("torch.cuda.synchronize"),
            patch("torch.profiler.profile", return_value=profiler),
        ):
            result = torch_profiler_kernel_us(
                dispatch,
                combine,
                None,
                num_tests=2,
                flush_l2=False,
                use_barrier=False,
                parse_kernels=parse_kineto_kernels,
                combine_prepare=dispatch if single_use else None,
                dispatch_complete=combine if strict_pairs else None,
            )
        self.assertEqual(result, (20.0, 40.0))
        return dispatched, combined

    def test_separate_combine_refreshes_single_use_handles(self):
        dispatched, combined = self.run_separate_pass(single_use=True)
        self.assertEqual(len(combined), 5)
        self.assertEqual(len(set(combined)), len(combined))
        self.assertEqual(dispatched[-len(combined) :], combined)

    def test_separate_combine_preserves_replayable_backend_behavior(self):
        dispatched, combined = self.run_separate_pass(single_use=False)
        self.assertEqual(len(combined), 5)
        self.assertEqual(set(combined), {dispatched[-1]})

    def test_separate_profiling_preserves_strict_dispatch_combine_pairs(self):
        dispatched, combined = self.run_separate_pass(single_use=True, strict_pairs=True)
        self.assertEqual(dispatched, combined)

    def test_staged_exchange_counts_all_launches_per_iteration(self):
        events = [
            event("hierarchicalDispatchKernel<7168>", 20, 200),
            event("dispatchGatewayExchangeKernel", 5, 100),
            event("hierarchicalCombineKernel<DispatchLayout::RANK_MAJOR>", 15, 150),
            event("combineGatewayExchangeKernel", 5, 50),
            event("combineGatewayFinishKernel", 5, 25),
            event("unrelatedKernel", 5, 999),
        ]
        self.assertEqual(parse_kineto_kernels(events), (60.0, 45.0))

    def test_native_single_launch_ignores_template_phase_names(self):
        events = [
            event("dispatchKernel<7168>", 5, 100),
            event("combineKernel<DispatchLayout::EXPERT_MAJOR>", 5, 200),
        ]
        self.assertEqual(parse_kineto_kernels(events), (20.0, 40.0))

    def test_kineto_prefers_timeline_union_span_for_overlapping_pdl_kernels(self):
        def act(name, start, end):
            return SimpleNamespace(
                key=name,
                count=1,
                self_device_time_total=end - start,
                time_range=SimpleNamespace(start=start, end=end),
                device_type=torch.autograd.DeviceType.CUDA,
            )

        prof_d = MagicMock()
        prof_d.__enter__.return_value.key_averages.return_value = [
            event("hierarchicalDispatchKernel<7168>", 4, 104),
            event("dispatchGatewayExchangeKernel", 2, 60),
        ]
        prof_d.__enter__.return_value.events.return_value = [
            act("hierarchicalDispatchKernel<7168>", 100, 112),
            act("dispatchGatewayExchangeKernel", 108, 138),
            act("hierarchicalDispatchKernel<7168>", 110, 150),
            act("hierarchicalDispatchKernel<7168>", 200, 212),
            act("dispatchGatewayExchangeKernel", 208, 238),
            act("hierarchicalDispatchKernel<7168>", 210, 250),
        ]
        prof_c = MagicMock()
        prof_c.__enter__.return_value.key_averages.return_value = [
            event("hierarchicalCombineKernelStream<7168>", 2, 92),
        ]
        prof_c.__enter__.return_value.events.return_value = [
            act("hierarchicalCombineKernelStream<7168>", 300, 346),
            act("hierarchicalCombineKernelStream<7168>", 400, 446),
        ]
        prime_prof = MagicMock()
        with (
            patch.dict(os.environ, {"EP_KINETO_SEPARATE": "1"}),
            patch("torch.ones"),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.profiler.profile", side_effect=[prime_prof, prof_d, prof_c]),
        ):
            disp_us, comb_us = torch_profiler_kernel_us(
                lambda: None,
                lambda _: None,
                None,
                num_tests=2,
                flush_l2=False,
                use_barrier=False,
                parse_kernels=parse_kineto_kernels,
            )
        # Union span is 50.0 (not legacy sum 82.0), combine is 46.0
        self.assertAlmostEqual(disp_us, 50.0)
        self.assertAlmostEqual(comb_us, 46.0)

    def test_kineto_cuda_graph_group_size_uses_expected_iterations(self):
        def act(name, start, end):
            return SimpleNamespace(
                key=name,
                count=1,
                self_device_time_total=end - start,
                time_range=SimpleNamespace(start=start, end=end),
                device_type=torch.autograd.DeviceType.CUDA,
            )

        num_tests = 2
        graph_group_size = 50
        total_iters = num_tests * graph_group_size
        activities = []
        t = 1000
        for _ in range(total_iters):
            activities.append(act("hierarchicalDispatchKernel<7168>", t, t + 12))
            activities.append(act("dispatchGatewayExchangeKernel", t + 8, t + 38))
            activities.append(act("hierarchicalDispatchKernel<7168>", t + 10, t + 50))
            activities.append(act("hierarchicalCombineKernelStream<7168>", t + 52, t + 98))
            t += 100

        prof = MagicMock()
        prof.__enter__.return_value.key_averages.return_value = [
            event("hierarchicalDispatchKernel<7168>", 2 * total_iters, 52 * total_iters),
            event("dispatchGatewayExchangeKernel", total_iters, 30 * total_iters),
            event("hierarchicalCombineKernelStream<7168>", total_iters, 46 * total_iters),
        ]
        prof.__enter__.return_value.events.return_value = activities
        prime_prof = MagicMock()
        with (
            patch.dict(os.environ, {"EP_KINETO_SEPARATE": "0"}),
            patch("torch.ones"),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.profiler.profile", side_effect=[prime_prof, prof]),
        ):
            disp_us, comb_us = torch_profiler_kernel_us(
                lambda: None,
                lambda _: None,
                None,
                num_tests=num_tests,
                flush_l2=False,
                use_barrier=False,
                parse_kernels=parse_kineto_kernels,
                graph_group_size=graph_group_size,
            )
        self.assertAlmostEqual(disp_us, 50.0)
        self.assertAlmostEqual(comb_us, 46.0)


if __name__ == "__main__":
    unittest.main()
