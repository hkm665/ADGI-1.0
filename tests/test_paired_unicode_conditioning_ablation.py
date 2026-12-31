import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("paired Unicode ablation tests require PyTorch")

from experiments.adgi_model_output.run_paired_unicode_conditioning_ablation import (
    _paired_initialization,
)


class PairedUnicodeConditioningAblationTests(unittest.TestCase):
    def test_arms_share_identical_initial_weights_and_report_trainable_parameters(self):
        result = _paired_initialization(
            [0x10000001],
            {
                "d_model": 8,
                "n_heads": 2,
                "n_layers": 1,
                "ff_dim": 16,
                "dropout": 0.0,
                "max_sequence_length": 16,
                "causal": True,
            },
            1729,
        )
        self.assertEqual(len(result["initial_state_sha256"]), 64)
        conditional = result["parameter_counts"]["conditional"]
        independent = result["parameter_counts"]["independent"]
        self.assertEqual(conditional["total"], independent["total"])
        self.assertEqual(
            conditional["trainable"] - independent["trainable"],
            (17 + 256) * 8,
        )
        self.assertEqual(
            conditional["total"] - conditional["trainable"],
            conditional["frozen"],
        )
        self.assertEqual(
            independent["total"] - independent["trainable"],
            independent["frozen"],
        )


if __name__ == "__main__":
    unittest.main()
