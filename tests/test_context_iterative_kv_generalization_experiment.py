import random
import unittest

import torch

from scripts.context_iterative_kv_generalization_experiment import (
    ARMS, HELDOUT_VARIABLE_IDS, TRAIN_VARIABLE_IDS, acceptance_exit_code,
    build_arms, evaluate_condition, make_program, make_schedule,
    predict_trace, train_arm,
)


class IterativeKVGeneralizationTests(unittest.TestCase):
    def test_program_has_unique_lhs_and_valid_chain(self):
        p = make_program(random.Random(91), 8, HELDOUT_VARIABLE_IDS)
        self.assertEqual(len(p["records"]), len(HELDOUT_VARIABLE_IDS))
        self.assertEqual(len({r[0] for r in p["records"]}), len(HELDOUT_VARIABLE_IDS))
        self.assertEqual(len(p["path"]), 8)

    def test_seen_and_heldout_evaluation_pools_have_equal_record_counts(self):
        from scripts.context_iterative_kv_generalization_experiment import EVAL_SEEN_VARIABLE_IDS
        self.assertEqual(len(EVAL_SEEN_VARIABLE_IDS), len(HELDOUT_VARIABLE_IDS))
        seen = make_program(random.Random(11), 4, EVAL_SEEN_VARIABLE_IDS)
        heldout = make_program(random.Random(12), 4, HELDOUT_VARIABLE_IDS)
        self.assertEqual(len(seen["records"]), len(heldout["records"]))

    def test_schedule_is_reproducible(self):
        a, sha_a = make_schedule(1729, steps=2)
        b, sha_b = make_schedule(1729, steps=2)
        self.assertEqual(a, b)
        self.assertEqual(sha_a, sha_b)

    def test_model_output_weight_is_tied_and_model_init_is_paired(self):
        arms = build_arms(1729)
        identity_model = arms["identity"][0]
        orthogonal_model = arms["orthogonal"][0]
        self.assertEqual(identity_model.token_embedding.weight.data_ptr(),
                         identity_model.lm_head.weight.data_ptr())
        self.assertTrue(torch.equal(identity_model.token_embedding.weight,
                                    orthogonal_model.token_embedding.weight))

    def test_orthogonal_arm_has_independent_orthogonal_query_and_key(self):
        arms = build_arms(1729)
        reader = arms["orthogonal"][1]
        eye = torch.eye(reader.query.weight.shape[0])
        self.assertTrue(torch.allclose(reader.query.weight.T @ reader.query.weight, eye, atol=1e-5))
        self.assertTrue(torch.allclose(reader.key.weight.T @ reader.key.weight, eye, atol=1e-5))
        self.assertFalse(torch.equal(reader.query.weight, reader.key.weight))

    def test_heldout_embedding_rows_are_not_updated(self):
        arms = build_arms(2718)
        schedule, _ = make_schedule(2718, steps=2)
        model, reader = arms["identity"]
        evidence = train_arm(model, reader, schedule, steps=2)
        self.assertTrue(evidence["heldout_embedding_rows_unchanged"])

    def test_inference_api_does_not_accept_or_need_oracle_fields(self):
        arms = build_arms(31415)
        model, reader = arms["identity"]
        p = make_program(random.Random(17), 3, TRAIN_VARIABLE_IDS)
        prediction, trace = predict_trace(model, reader, p["query_variable"], p["records"])
        self.assertIsInstance(prediction, int)
        self.assertGreaterEqual(len(trace), 1)
        self.assertNotIn("path", trace[0])
        self.assertNotIn("target", trace[0])

    def test_eval_emits_per_hop_diagnostics_and_real_order_hash(self):
        arms = build_arms(42424)
        model, reader = arms["identity"]
        rng = random.Random(19)
        programs = [make_program(rng, 2, HELDOUT_VARIABLE_IDS),
                    make_program(rng, 3, HELDOUT_VARIABLE_IDS)]
        result = evaluate_condition(model, reader, programs, permutation_seed=73)
        self.assertEqual(len(result["record_order_schedule_sha256"]), 64)
        self.assertEqual(len(result["per_hop"]), 8)
        self.assertIn("query_identity_accuracy", result["per_hop"][0])
        self.assertIn("retrieval_accuracy", result["per_hop"][0])
        self.assertIn("retrieval_given_correct_query_accuracy", result["per_hop"][0])
        self.assertIn("next_hop_token_accuracy", result["per_hop"][0])
        self.assertIn("first_error_hop_counts", result)

    def test_acceptance_gate_fails_closed(self):
        self.assertEqual(acceptance_exit_code({"failed_acceptance_gates": []}), 0)
        self.assertEqual(acceptance_exit_code({"failed_acceptance_gates": ["heldout"]}), 1)
        with self.assertRaises(ValueError):
            acceptance_exit_code({"acceptance_gates": {"heldout": False}})


if __name__ == "__main__":
    unittest.main()
