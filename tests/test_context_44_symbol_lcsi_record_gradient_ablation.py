import unittest

from scripts import context_44_symbol_lcsi_record_gradient_ablation as experiment
from scripts.context_44_symbol_pointer_factorial import (
    TRAIN_KEYS, build_seed_data,
)


class LCSIMemoryRecordEncoderTests(unittest.TestCase):
    def test_record_encoder_modes_use_real_lcsi_typed_record_contract(self):
        data = build_seed_data(120011)
        model, _ = experiment._build_model(120011)
        ids, types, mask = experiment._record_inputs(TRAIN_KEYS[:8], data)
        legacy, legacy_mask = experiment._encode_record_vectors(
            model, ids, types, mask, "legacy_lcsi_record_encoder"
        )
        shared, shared_mask = experiment._encode_record_vectors(
            model, ids, types, mask, "shared_transformer_record_encoder"
        )
        self.assertEqual(tuple(legacy.shape), (1, 8, model.config.d_model))
        self.assertEqual(tuple(shared.shape), (1, 8, model.config.d_model))
        self.assertTrue(legacy_mask.all().item())
        self.assertTrue(shared_mask.all().item())
        self.assertFalse(experiment.torch.allclose(legacy, shared))

    def test_query_uses_actual_lcsi_cross_attention_path(self):
        data = build_seed_data(130003)
        model, _ = experiment._build_model(130003)
        ids, types, mask = experiment._record_inputs(TRAIN_KEYS[:8], data)
        vectors, record_mask = experiment._encode_record_vectors(
            model, ids, types, mask, "legacy_lcsi_record_encoder"
        )
        query_ids = experiment._prompt_ids(
            TRAIN_KEYS[:2], "query", data["query_maps"]
        )
        with experiment.torch.no_grad():
            model.layers[0].cognitive_state_cross_gate.fill_(0.5)
            first = experiment._query_states(model, query_ids, vectors, record_mask)
            changed = experiment._query_states(
                model, query_ids, vectors + 0.25, record_mask
            )
        self.assertEqual(tuple(first.shape), (2, model.config.d_model))
        self.assertFalse(experiment.torch.allclose(first, changed))

    def test_five_seed_set_is_disjoint_from_qk_exploration_and_confirmation(self):
        old = {
            1729, 2718, 3141, 5772, 8191, 31415, 42424, 65537,
            10007, 20011, 30013, 40009, 50021,
            60013, 70001, 80021, 90001, 100003,
            120011, 130003, 140009, 150001, 160001,
        }
        self.assertEqual(len(experiment.SEEDS), 5)
        self.assertEqual(len(set(experiment.SEEDS)), 5)
        self.assertTrue(set(experiment.SEEDS).isdisjoint(old))

    def test_candidate_row_permutation_gate_ignores_numeric_diagnostics(self):
        checks = {
            "canonical_address_scores_invariant": True,
            "canonical_address_scores_max_abs_delta": 0.0,
            "canonical_address_scores_atol": 1e-5,
            "canonical_address_scores_rtol": 1e-6,
            "predicted_keys_invariant": True,
            "predicted_values_invariant": True,
        }
        required = (
            "canonical_address_scores_invariant",
            "predicted_keys_invariant",
            "predicted_values_invariant",
        )
        self.assertTrue(experiment._all_true_boolean_gates(checks, required))
        checks["predicted_keys_invariant"] = False
        self.assertFalse(experiment._all_true_boolean_gates(checks, required))
        checks["predicted_keys_invariant"] = 1
        self.assertFalse(experiment._all_true_boolean_gates(checks, required))

    def test_canonical_score_comparison_tolerates_reduction_noise_not_real_changes(self):
        torch = experiment.torch
        keys = [(0, 0, 0), (0, 1, 0), (1, 0, 1)]
        base = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        row_order = [2, 0, 1]
        permuted_keys = [keys[index] for index in row_order]
        permuted_scores = base[:, row_order] + 1e-6

        base_canonical = experiment._canonical_score_matrix(base, keys)
        permuted_canonical = experiment._canonical_score_matrix(
            permuted_scores, permuted_keys
        )
        comparison = experiment._compare_canonical_score_matrices(
            base_canonical, permuted_canonical
        )
        self.assertTrue(comparison["passed"])
        self.assertLessEqual(comparison["max_abs_delta"], 1e-5)

        changed = permuted_canonical.clone()
        changed[0, 0] += 1e-3
        rejected = experiment._compare_canonical_score_matrices(
            base_canonical, changed
        )
        self.assertFalse(rejected["passed"])

    def test_one_step_smoke_runs_both_lcsi_encoder_arms(self):
        result = experiment.run(
            steps=1, seeds=(120011,), include_negative_control=False
        )
        self.assertEqual(len(result["per_seed"]), 1)
        rows = result["per_seed"][0]["arms"]
        self.assertEqual(
            {row["encoder_mode"] for row in rows},
            set(experiment.ENCODER_MODES),
        )
        self.assertEqual(len({row["training"]["initial_model_sha256"] for row in rows}), 1)
        self.assertEqual(len({row["training"]["initial_reader_sha256"] for row in rows}), 1)
        self.assertEqual(len({experiment._sha(row["training"]["schedule_step_sha256"]) for row in rows}), 1)
        by_mode = {row["encoder_mode"]: row for row in rows}
        self.assertGreater(
            by_mode["shared_transformer_record_encoder"]["training"]["record_encoder_delta_l2"],
            0,
        )
        self.assertEqual(
            by_mode["shared_transformer_record_encoder_stopgrad"]["training"]["record_encoder_delta_l2"],
            0,
        )
        for row in rows:
            self.assertEqual(row["training"]["steps"], 1)
            self.assertEqual(
                row["training"]["per_step_train_only_audit_pass_count"], 1
            )
            self.assertEqual(
                row["heldout"]["summary"]["global_margin_denominator"], 36
            )

    def test_stopgrad_arm_preserves_forward_vectors_but_blocks_record_branch_gradients(self):
        data = build_seed_data(210011)
        model, _ = experiment._build_model(210011)
        ids, types, mask = experiment._record_inputs(TRAIN_KEYS[:8], data)
        joint, _ = experiment._encode_record_vectors(
            model, ids, types, mask, "shared_transformer_record_encoder"
        )
        stopped, _ = experiment._encode_record_vectors(
            model, ids, types, mask, "shared_transformer_record_encoder_stopgrad"
        )
        self.assertTrue(experiment.torch.allclose(joint.detach(), stopped))
        self.assertTrue(joint.requires_grad)
        self.assertFalse(stopped.requires_grad)

    def test_stable_argmax_uses_semantic_key_for_exact_ties(self):
        torch = experiment.torch
        keys = [(1, 0, 0), (0, 1, 0), (2, 0, 0)]
        scores = torch.tensor([0.75, 0.75, 0.10])
        first_index = experiment._stable_argmax_by_key(scores, keys)
        self.assertEqual(keys[first_index], (0, 1, 0))

        order = [1, 2, 0]
        permuted_keys = [keys[index] for index in order]
        permuted_scores = scores[order]
        second_index = experiment._stable_argmax_by_key(
            permuted_scores, permuted_keys
        )
        self.assertEqual(permuted_keys[second_index], (0, 1, 0))
        self.assertEqual(keys[first_index], permuted_keys[second_index])

    def test_stable_argmax_preserves_unique_maximum(self):
        scores = experiment.torch.tensor([0.1, 0.9, 0.3])
        keys = [(0, 0, 0), (2, 0, 0), (1, 0, 0)]
        index = experiment._stable_argmax_by_key(scores, keys)
        self.assertEqual(index, 1)

    def test_soft_copy_ties_follow_the_pointer_record_key_tie_break(self):
        torch = experiment.torch
        keys = [(2, 0, 0), (0, 0, 0), (1, 0, 0)]
        rhs_ids = [10, 99, 50]
        weights = torch.tensor([0.5, 0.5, 0.1])
        pointer_index = experiment._stable_argmax_by_key(weights, keys)
        soft_copy_rhs = experiment._stable_soft_copy_top1(
            weights, keys, rhs_ids
        )
        self.assertEqual(keys[pointer_index], (0, 0, 0))
        self.assertEqual(soft_copy_rhs, rhs_ids[pointer_index])

        order = [2, 0, 1]
        permuted_keys = [keys[i] for i in order]
        permuted_rhs = [rhs_ids[i] for i in order]
        permuted_weights = weights[order]
        permuted_index = experiment._stable_argmax_by_key(
            permuted_weights, permuted_keys
        )
        permuted_soft_copy = experiment._stable_soft_copy_top1(
            permuted_weights, permuted_keys, permuted_rhs
        )
        self.assertEqual(permuted_keys[permuted_index], (0, 0, 0))
        self.assertEqual(
            permuted_soft_copy, permuted_rhs[permuted_index]
        )


if __name__ == "__main__":
    unittest.main()
