import random
import unittest

import torch

from scripts.context_multihop_variable_binding_experiment import (
    SEEDS, make_program,
)
from scripts.context_iterative_kv_variable_binding import (
    IterativeKeyValueReader, acceptance_exit_code, build_pair, make_schedule,
    _paired_predictions, _paired_record_orders, predict_candidate, train_arm,
)


class IterativeKVVariableBindingTests(unittest.TestCase):
    def test_reader_is_permutation_invariant_over_records(self):
        torch.manual_seed(41)
        reader = IterativeKeyValueReader(32)
        query = torch.randn(2, 32)
        lhs = torch.randn(2, 12, 32)
        rhs = torch.arange(10, 22, dtype=torch.long).repeat(2, 1)
        mask = torch.ones(2, 12, dtype=torch.bool)
        first, _ = reader(query, lhs, rhs, mask)
        order = torch.randperm(12)
        second, _ = reader(query, lhs[:, order], rhs[:, order], mask[:, order])
        self.assertTrue(torch.allclose(first, second, atol=1e-6, rtol=1e-6))

    def test_matching_symbol_receives_highest_initial_attention(self):
        torch.manual_seed(17)
        reader = IterativeKeyValueReader(32)
        lhs = torch.randn(1, 12, 32)
        rhs = torch.arange(10, 22, dtype=torch.long).unsqueeze(0)
        selected = 7
        query = lhs[:, selected].clone()
        _, weights = reader(query, lhs, rhs, torch.ones(1, 12, dtype=torch.bool))
        self.assertEqual(int(weights.argmax(dim=-1).item()), selected)

    def test_reader_uses_one_frozen_shared_address_projection(self):
        reader = IterativeKeyValueReader(32)
        self.assertFalse(hasattr(reader, "query"))
        self.assertFalse(hasattr(reader, "key"))
        self.assertFalse(reader.address.weight.requires_grad)
        self.assertTrue(torch.equal(reader.address.weight, torch.eye(32)))
        self.assertFalse(reader.log_temperature.requires_grad)

    def test_contextual_address_encoder_is_symmetric_for_query_and_lhs(self):
        from scripts.context_iterative_kv_variable_binding import _address_hidden
        model = build_pair(SEEDS[0])[0][0]
        ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
        query_state = _address_hidden(model, ids[:, 0])
        lhs_states = _address_hidden(model, ids)
        self.assertTrue(torch.allclose(query_state, lhs_states[:, 0], atol=1e-7, rtol=1e-7))

    def test_paired_arms_have_identical_initialization(self):
        (control_model, control_reader), (candidate_model, candidate_reader) = build_pair(SEEDS[0])
        for left, right in (
            (control_model, candidate_model),
            (control_reader, candidate_reader),
        ):
            left_params = dict(left.named_parameters())
            right_params = dict(right.named_parameters())
            self.assertEqual(left_params.keys(), right_params.keys())
            for name in left_params:
                self.assertTrue(torch.equal(left_params[name], right_params[name]), name)

    def test_paired_record_orders_are_deterministic_and_strict_reversals(self):
        rng = random.Random(812)
        programs = [make_program(rng, 3) for _ in range(4)]
        first, rows_a = _paired_record_orders(programs, seed=91)
        second, rows_b = _paired_record_orders(programs, seed=91)
        self.assertEqual(rows_a, rows_b)
        self.assertEqual(first, second)
        for i, program in enumerate(programs):
            sampled, reversed_sampled = first[2 * i:2 * i + 2]
            expected = [program["records"][j] for j in rows_a[i]]
            self.assertEqual(sampled["records"], expected)
            self.assertEqual(reversed_sampled["records"], list(reversed(expected)))

    def test_schedule_is_reproducible(self):
        first, digest_a = make_schedule(SEEDS[0], steps=2)
        second, digest_b = make_schedule(SEEDS[0], steps=2)
        self.assertEqual(first, second)
        self.assertEqual(digest_a, digest_b)

    def test_end_to_end_heldout_symbol_lookup_copies_untrained_rhs_token(self):
        from scripts.context_iterative_kv_variable_binding import _address_hidden, _query_hidden
        (model, reader), _ = build_pair(SEEDS[0])
        model.eval()
        query_ids = torch.tensor([42], dtype=torch.long)
        lhs_ids = torch.tensor([[42, 43]], dtype=torch.long)
        rhs_ids = torch.tensor([[43, 60]], dtype=torch.long)
        query_state = _query_hidden(model, query_ids)
        lhs_states = _address_hidden(model, lhs_ids)
        logits, weights = reader(
            query_state, lhs_states, rhs_ids, torch.ones_like(lhs_ids, dtype=torch.bool),
        )
        self.assertEqual(int(weights.argmax(dim=-1).item()), 0)
        self.assertEqual(int(logits.argmax(dim=-1).item()), 43)

    def test_candidate_trains_model_while_reader_remains_fixed(self):
        schedule, _ = make_schedule(SEEDS[0], steps=3)
        (_, _), evidence = train_arm(SEEDS[0], schedule, candidate=True)
        self.assertGreater(evidence["changed_model_parameter_count"], 0)
        self.assertEqual(evidence["changed_reader_parameter_count"], 0)
        self.assertNotEqual(
            evidence["initial_parameter_sha256"],
            evidence["final_parameter_sha256"],
        )

    def test_reader_copies_rhs_tokens_without_lm_head_support(self):
        reader = IterativeKeyValueReader(8, vocab_size=64)
        query = torch.randn(1, 8)
        keys = torch.randn(1, 3, 8)
        rhs_ids = torch.tensor([[42, 43, 60]], dtype=torch.long)
        logits, weights = reader(query, keys, rhs_ids, torch.ones(1, 3, dtype=torch.bool))
        probabilities = logits.exp()
        self.assertTrue(torch.allclose(probabilities[0, 42], weights[0, 0]))
        self.assertTrue(torch.allclose(probabilities[0, 43], weights[0, 1]))
        self.assertTrue(torch.allclose(probabilities[0, 60], weights[0, 2]))
        self.assertEqual(float(probabilities[0, 41]), 0.0)

    def test_candidate_inference_returns_a_token_without_oracle(self):
        (_, _), (model, reader) = build_pair(SEEDS[0])
        program = make_program(random.Random(99), 3)
        # Inference must not need the oracle path labels at all.
        program.pop("path")
        prediction = predict_candidate(model, reader, program)
        self.assertIsInstance(prediction, int)

    def test_paired_evaluation_emits_real_permutation_digest(self):
        (model, reader), _ = build_pair(SEEDS[0])
        rng = random.Random(1001)
        programs = [make_program(rng, 2), make_program(rng, 3)]
        result = _paired_predictions(
            model, reader, programs, seed=73, candidate=True,
        )
        self.assertEqual(len(result["predictions"]), 2 * len(programs))
        self.assertEqual(len(result["record_order_schedule_sha256"]), 64)

    def test_scientific_gate_exit_code_fails_closed(self):
        self.assertEqual(acceptance_exit_code({"failed_acceptance_gates": []}), 0)
        self.assertEqual(acceptance_exit_code({"failed_acceptance_gates": ["accuracy"]}), 1)
        with self.assertRaises(ValueError):
            acceptance_exit_code({"acceptance_gates": {"accuracy": False}})


if __name__ == "__main__":
    unittest.main()
