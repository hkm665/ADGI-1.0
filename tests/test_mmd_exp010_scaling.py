import unittest

import numpy as np

from experiments.causal_transportability.run_mmd_exp010_scaling import (
    mmd_scaling_metrics,
    nested_subsample_indices,
    scaling_caps,
)


class TestMmdScaling(unittest.TestCase):
    def test_nested_subsamples_are_deterministic_and_value_independent(self):
        a = nested_subsample_indices(2400, [512, 1024, 2048, 2400], seed=77)
        b = nested_subsample_indices(2400, [512, 1024, 2048, 2400], seed=77)
        for size in (512, 1024, 2048, 2400):
            np.testing.assert_array_equal(a[size], b[size])
        self.assertTrue(np.array_equal(a[512], a[1024][:512]))
        self.assertTrue(np.array_equal(a[1024], a[2048][:1024]))
        self.assertTrue(np.array_equal(a[2048], a[2400][:2048]))

    def test_unequal_sample_sizes_use_separate_corrections(self):
        out = mmd_scaling_metrics(700, 2400)
        self.assertGreater(out["source_correction"], out["target_correction"])
        self.assertAlmostEqual(
            out["total_mmd_correction"],
            out["source_correction"] + out["target_correction"],
        )

    def test_more_samples_reduce_bound_and_increase_pairwise_work(self):
        small = mmd_scaling_metrics(512, 512)
        large = mmd_scaling_metrics(2400, 2400)
        self.assertLess(large["total_mmd_correction"], small["total_mmd_correction"])
        self.assertGreater(large["complete_kernel_pair_count"], small["complete_kernel_pair_count"])
        self.assertLess(large["added_target_ate_half_width"], small["added_target_ate_half_width"])

    def test_reference_scaling_values(self):
        out = mmd_scaling_metrics(512, 512)
        self.assertAlmostEqual(out["total_mmd_correction"], 0.35005448257368355, places=12)
        self.assertAlmostEqual(out["added_target_ate_half_width"], 0.07001089651473671, places=12)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            nested_subsample_indices(10, [11], seed=1)
        with self.assertRaises(ValueError):
            mmd_scaling_metrics(0, 100)


if __name__ == "__main__":
    unittest.main()
