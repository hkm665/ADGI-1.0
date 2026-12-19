import unittest

import torch

from scripts import context_lcsi_shared_address_encoder_factorial as experiment


class LCSIVsSharedTransformerAddressEncoderTests(unittest.TestCase):
    def test_frozen_44_symbol_inventory_is_exact(self):
        data = experiment.build_seed_data(experiment.SEEDS[0])
        audit = experiment._protocol_audit(data)
        self.assertTrue(all(audit.values()), audit)
        self.assertEqual(len(experiment.ALL_PAIRS), 44)
        self.assertEqual(len(experiment.TRAIN_PAIRS), 32)
        self.assertEqual(len(experiment.HELDOUT_PAIRS), 12)
        self.assertEqual(len(experiment.TRAIN_KEYS), 96)
        self.assertEqual(len(experiment.HELDOUT_KEYS), 36)
        self.assertEqual(len(experiment.ALL_KEYS), 132)
        self.assertEqual(len(experiment.ARMS), 12)

    def test_legacy_lcsi_path_calls_real_record_encoder_and_backpropagates(self):
        seed = experiment.SEEDS[0]
        data = experiment.build_seed_data(seed)
        model = experiment.build_model_for_seed(seed)
        encoded = experiment._encode(
            model, experiment.TRAIN_KEYS, "record", data, "lcsi",
        )
        self.assertEqual(tuple(encoded.shape), (96, experiment.DIMENSION))
        self.assertTrue(torch.isfinite(encoded).all().item())
        encoded.square().mean().backward()
        final_projection = model.cognitive_state_record_mlp[2]
        self.assertIsNotNone(final_projection.weight.grad)
        self.assertGreater(float(final_projection.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(model.context_type_embedding.weight.grad)
        self.assertGreater(float(model.context_type_embedding.weight.grad.abs().sum()), 0.0)

    def test_legacy_lcsi_encoder_is_record_only(self):
        seed = experiment.SEEDS[0]
        data = experiment.build_seed_data(seed)
        model = experiment.build_model_for_seed(seed)
        with self.assertRaisesRegex(ValueError, "defined only for record keys"):
            experiment._encode(model, experiment.TRAIN_KEYS, "query", data, "lcsi")

    def test_one_step_smoke_runs_all_arms_and_three_address_copy_controls(self):
        result = experiment.run(
            steps=1,
            seeds=(experiment.SEEDS[0],),
            arms=experiment.ARMS,
            include_negative_control=False,
        )
        rows = result["per_seed"][0]["arms"]
        self.assertEqual(len(rows), 12)
        self.assertEqual(len(result["paired_encoder_contrast_per_seed"][0]["pairs"]), 6)
        for row in rows:
            self.assertTrue(row["training"]["per_optimizer_step_train_only_audit"])
            self.assertTrue(row["controls"]["candidate_row_permutation"]["passed"])
            self.assertTrue(row["controls"]["record_value_derangement"]["passed"])
            self.assertTrue(row["controls"]["record_key_permutation"]["passed"])
            self.assertEqual(row["unseen"]["query_count"], 36)
            self.assertEqual(row["unseen"]["candidate_count"], 132)

    def test_two_label_shuffle_controls_are_reported(self):
        result = experiment.run(
            steps=1,
            seeds=(experiment.SEEDS[0],),
            arms=experiment.ARMS,
            include_negative_control=True,
        )
        rows = result["label_shuffle_negative_control"]
        self.assertEqual(
            {row["arm"] for row in rows},
            set(experiment.NEGATIVE_CONTROL_ARMS),
        )
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(len(row["unseen"]["rows"]), 36)
            self.assertIn("global_chance_upper_tail_p", row)
            self.assertIn("same_lhs_slot_chance_upper_tail_p", row)


if __name__ == "__main__":
    unittest.main()
