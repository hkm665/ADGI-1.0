import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.adaptive_gpu_dimension_scheduler import (
    accumulate_chunk_gradients,
    autotune_dimension_windows,
)


class AdaptiveDimensionSchedulerTests(unittest.TestCase):
    def test_selects_best_measured_throughput_not_largest_candidate(self):
        durations = {1: 0.010, 2: 0.012, 4: 0.030, 8: 0.080}
        calls = []
        def trial(width):
            calls.append(width)
            # Deterministic representative-step timing model.
            import time
            time.sleep(durations[width])
        plan = autotune_dimension_windows(
            8, trial, candidates=(1, 2, 4, 8), device="cpu",
            warmup=0, repeats=1,
        )
        self.assertEqual(plan.largest_tested_feasible_parallel_windows, 8)
        self.assertEqual(plan.selected_parallel_windows, 2)
        self.assertEqual(plan.chunks, 4)
        self.assertEqual(list(plan.iter_slices()), [
            slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8)
        ])
        self.assertEqual(set(calls), {1, 2, 4, 8})

    def test_fixed_workload_throughput_does_not_reward_larger_chunk_twice(self):
        durations = {1: 0.010, 2: 0.012, 4: 0.030, 8: 0.080}
        def trial(width):
            import time
            time.sleep(durations[width])
        plan = autotune_dimension_windows(
            8, trial, candidates=(1, 2, 4, 8), device="cpu",
            warmup=0, repeats=1, work_windows_per_trial=8,
        )
        # All candidates execute the same 8-window logical workload, so the
        # fastest complete trial wins; candidate width is not extra work.
        self.assertEqual(plan.selected_parallel_windows, 1)
        self.assertAlmostEqual(
            plan.measurements[0].windows_per_second,
            8 / plan.measurements[0].median_seconds,
        )

    def test_non_divisible_logical_width_uses_short_final_chunk(self):
        plan = autotune_dimension_windows(
            10, lambda width: None, candidates=(3,), device="cpu",
            warmup=0, repeats=1,
        )
        self.assertEqual(plan.chunks, 4)
        self.assertEqual(list(plan.iter_slices())[-1], slice(9, 10))

    def test_duplicate_candidates_are_normalized_and_sorted(self):
        plan = autotune_dimension_windows(
            6, lambda width: None, candidates=(4, 2, 4, 1), device="cpu",
            warmup=0, repeats=1,
        )
        self.assertEqual(
            [item.parallel_windows for item in plan.measurements], [1, 2, 4]
        )

    def test_invalid_candidates_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one candidate"):
            autotune_dimension_windows(
                4, lambda width: None, candidates=(0, 8), device="cpu",
                warmup=0, repeats=1,
            )

    @unittest.skipIf(torch is None, "PyTorch is required")
    def test_chunk_gradient_accumulation_matches_full_batch(self):
        from adgi.adaptive_gpu_dimension_scheduler import accumulate_chunk_gradients
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
        full_loss = (x.square()).mean()
        full_grad = torch.autograd.grad(full_loss, x)[0]

        y = x.detach().clone().requires_grad_()
        losses = [(y[:2].square().sum() / 4), (y[2:].square().sum() / 4)]
        accumulate_chunk_gradients(losses)
        torch.testing.assert_close(y.grad, full_grad)

    @unittest.skipIf(torch is None, "PyTorch is required")
    def test_optimizer_is_not_stepped_inside_chunk_accumulation(self):
        p = torch.nn.Parameter(torch.tensor([1.0]))
        opt = torch.optim.SGD([p], lr=0.1)
        opt.zero_grad()
        accumulate_chunk_gradients([(p.square()).sum() / 2, ((p - 3).square()).sum() / 2])
        self.assertEqual(p.item(), 1.0)
        opt.step()
        self.assertNotEqual(p.item(), 1.0)


if __name__ == "__main__":
    unittest.main()
