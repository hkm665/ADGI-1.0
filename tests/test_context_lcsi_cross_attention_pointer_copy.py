import unittest

import torch

from scripts import context_lcsi_cross_attention_pointer_copy as experiment


class RealLCSICrossAttentionPointerCopyTests(unittest.TestCase):
    def test_frozen_44_symbol_inventory_and_protocol(self):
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

    def test_active_query_path_reaches_real_cross_attention_gate(self):
        seed = experiment.SEEDS[0]
        data = experiment.build_seed_data(seed)
        model = experiment.build_model_for_seed(seed)
        record_vectors, record_mask = experiment._record_vectors(
            model, experiment.TRAIN_KEYS[:12], data, "legacy_lcsi",
        )
        query_states = experiment._query_states(
            model, experiment.TRAIN_KEYS[:2], data,
            experiment.TRAIN_KEYS[:12], record_vectors, record_mask, "active",
        )
        query_states.square().mean().backward()
        gate = model.layers[0].cognitive_state_cross_gate
        self.assertIsNotNone(gate.grad)
        self.assertNotEqual(float(gate.grad), 0.0)

    def test_bypass_path_does_not_invoke_cross_attention_modules(self):
        seed = experiment.SEEDS[0]
        data = experiment.build_seed_data(seed)
        schedule, _ = experiment.build_schedule(seed, steps=3)
        (_, _), evidence = experiment._train_one(
            seed, data, schedule, "shared_transformer__bypass__fixed_identity",
        )
        self.assertEqual(evidence["cross_attention_changed_parameter_count"], 0)
        self.assertEqual(evidence["cross_attention_gate_value"], 0.0)
        self.assertTrue(evidence["cross_attention_contract_passed"])
        self.assertTrue(all(
            item["nonzero_steps"] == 0
            for item in evidence["cross_attention_gradient_metrics"].values()
        ))

    def test_active_path_opens_gate_and_updates_cross_attention(self):
        seed = experiment.SEEDS[0]
        data = experiment.build_seed_data(seed)
        schedule, _ = experiment.build_schedule(seed, steps=8)
        (_, _), evidence = experiment._train_one(
            seed, data, schedule, "shared_transformer__active__fixed_identity",
        )
        self.assertNotEqual(evidence["cross_attention_gate_value"], 0.0)
        self.assertGreater(evidence["cross_attention_changed_parameter_count"], 0)

    def test_legacy_record_encoder_updates_but_shared_path_does_not(self):
        seed = experiment.SEEDS[0]
        data = experiment.build_seed_data(seed)
        schedule, _ = experiment.build_schedule(seed, steps=3)
        (_, _), legacy = experiment._train_one(
            seed, data, schedule, "legacy_lcsi__bypass__fixed_identity",
        )
        (_, _), shared = experiment._train_one(
            seed, data, schedule, "shared_transformer__bypass__fixed_identity",
        )
        self.assertGreater(legacy["changed_lcsi_record_encoder_parameter_count"], 0)
        self.assertEqual(shared["changed_lcsi_record_encoder_parameter_count"], 0)

    def test_stable_argmax_is_invariant_to_candidate_row_order(self):
        keys = [experiment.ALL_KEYS[7], experiment.ALL_KEYS[2], experiment.ALL_KEYS[5]]
        scores = torch.tensor([0.75, 0.75, 0.2])
        selected_key = keys[experiment._stable_argmax(scores, keys)]
        permutation = [2, 0, 1]
        permuted_keys = [keys[index] for index in permutation]
        permuted_scores = scores[permutation]
        selected_permuted_key = permuted_keys[
            experiment._stable_argmax(permuted_scores, permuted_keys)
        ]
        self.assertEqual(selected_key, min(keys[:2]))
        self.assertEqual(selected_key, selected_permuted_key)

    def test_one_step_smoke_runs_all_arms_and_pointer_controls(self):
        result = experiment.run(
            steps=1,
            seeds=(experiment.SEEDS[0],),
            arms=experiment.ARMS,
            include_negative_control=False,
        )
        rows = result["per_seed"][0]["arms"]
        self.assertEqual(len(rows), 12)
        self.assertEqual(len(result["paired_cross_attention_contrast_per_seed"][0]["pairs"]), 6)
        for row in rows:
            self.assertTrue(row["training"]["per_optimizer_step_train_only_audit"])
            self.assertTrue(
                row["controls"]["candidate_row_permutation"]["passed"],
                f'{row["arm"]}: {row["controls"]["candidate_row_permutation"]}',
            )
            self.assertTrue(row["controls"]["record_value_derangement"]["passed"])
            self.assertTrue(row["controls"]["record_key_permutation"]["passed"])
            self.assertEqual(row["unseen"]["query_count"], 36)
            self.assertEqual(row["unseen"]["candidate_count"], 132)

    def test_two_active_label_shuffle_controls_are_reported(self):
        result = experiment.run(
            steps=1,
            seeds=(experiment.SEEDS[0],),
            arms=experiment.ARMS,
            include_negative_control=True,
        )
        rows = result["label_shuffle_negative_control"]
        self.assertEqual({row["arm"] for row in rows}, set(experiment.NEGATIVE_CONTROL_ARMS))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(len(row["unseen"]["rows"]), 36)
            self.assertIn("global_chance_upper_tail_p", row)
            self.assertIn("same_lhs_slot_chance_upper_tail_p", row)


if __name__ == "__main__":
    unittest.main()
