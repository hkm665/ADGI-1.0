import unittest

from scripts.context_factorized_objective_three_arm_gradient_diagnostic import (
    ARMS, train_arm,
)
from scripts.context_heldout_composition_experiment import SEEDS, HELDOUT_BY_SEED
from scripts.context_factorized_composition_experiment import build_experiment_model


class FactorizedObjectiveGradientDiagnosticTests(unittest.TestCase):
    def test_three_arms_share_initialization_and_measure_clipping(self):
        seed = SEEDS[0]
        heldout = HELDOUT_BY_SEED[0]
        template = build_experiment_model(seed)
        state = {name: value.detach().clone() for name, value in template.state_dict().items()}
        del template
        rows = [train_arm(seed, heldout, arm, steps=2, initial_state=state) for arm in ARMS]
        self.assertEqual(len({row["initial_parameter_fingerprint"] for row in rows}), 1)
        self.assertEqual(len({row["training_schedule_sha256"] for row in rows}), 1)
        for row in rows:
            snapshot = row["snapshots"]["1"]
            self.assertIn("main_loss", snapshot)
            self.assertIn("factor_ce_loss", snapshot)
            self.assertIn("consistency_kl_loss", snapshot)
            self.assertIn("raw_auxiliary_loss", snapshot)
            self.assertAlmostEqual(snapshot["optimized_auxiliary_loss"], snapshot["raw_auxiliary_loss"] * 0.5)
            self.assertIn("factorized_value_head_aux_gradient_norm", snapshot)
            self.assertIn("shared_gradient_norm_before_global_clip", snapshot)
            self.assertIn("shared_gradient_norm_after_global_clip", snapshot)
            self.assertIn("shared_gradient_clip_scale", snapshot)
            self.assertGreaterEqual(snapshot["shared_gradient_norm_before_global_clip"], 0.0)
            self.assertGreaterEqual(snapshot["shared_gradient_norm_after_global_clip"], 0.0)
        self.assertEqual(rows[0]["snapshots"]["1"]["factorized_value_head_aux_gradient_norm"], 0.0)
        self.assertGreater(rows[1]["snapshots"]["1"]["factorized_value_head_aux_gradient_norm"], 0.0)
        self.assertGreater(rows[2]["snapshots"]["1"]["factorized_value_head_aux_gradient_norm"], 0.0)
        self.assertIsNone(rows[0]["snapshots"]["1"]["shared_main_aux_gradient_cosine"])
        self.assertIsNotNone(rows[1]["snapshots"]["1"]["shared_main_aux_gradient_cosine"])
        self.assertIsNotNone(rows[2]["snapshots"]["1"]["shared_main_aux_gradient_cosine"])


if __name__ == "__main__":
    unittest.main()
