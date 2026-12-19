import random
import unittest

import torch

from scripts.context_multihop_variable_binding_experiment import (
    SEEDS, make_program,
)
from scripts.context_iterative_kv_variable_binding import (
    IterativeKeyValueReader, acceptance_exit_code, build_pair, make_schedule,
    _address_hidden, _candidate_trace_metrics, _paired_predictions,
    _paired_record_orders, predict_candidate, train_arm,
)


class IterativeKVVariableBindingTests(unittest.TestCase):
    def test_reader_is_permutation_invariant_over_records(self):
        torch.manual_seed(41)
        reader = IterativeKeyValueReader(32)
        query = torch.randn(2, 32)
        lhs = torch.randn(2, 12, 32)
        rhs = torch.randn(2, 12, 32)
        mask = torch.ones(2, 12, dtype=torch.bool)
        first, _ = reader(query, lhs, rhs, mask)
        order = torch.randperm(12)
        second, _ = reader(query, lhs[:, order], rhs[:, order], mask[:, order])
        self.assertTrue(torch.allclose(first, second, atol=1e-6, rtol=1e-6))

    def test_matching_symbol_receives_highest_initial_attention(self):
        torch.manual_seed(17)
        reader = IterativeKeyValueReader(32)
        lhs = torch.randn(1, 12, 32)
        rhs = torch.randn(1, 12, 32)
        selected = 7
        query = lhs[:, selected].clone()
        _, weights = reader(query, lhs, rhs, torch.ones(1, 12, dtype=torch.bool))
        self.assertEqual(int(weights.argmax(dim=-1).item()), selected)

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

    def test_candidate_trains_reader_and_model(self):
        schedule, _ = make_schedule(SEEDS[0], steps=3)
        (_, _), evidence = train_arm(SEEDS[0], schedule, candidate=True)
        self.assertGreater(evidence["changed_model_parameter_count"], 0)
        self.assertGreater(evidence["changed_reader_parameter_count"], 0)
        self.assertNotEqual(
            evidence["initial_parameter_sha256"],
            evidence["final_parameter_sha256"],
        )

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


    def test_query_and_record_addresses_share_the_same_encoder(self):
        (model, _reader), _ = build_pair(SEEDS[0])
        ids = torch.tensor([[10, 11, 12], [13, 14, 15]], dtype=torch.long)
        encoded = _address_hidden(model, ids)
        self.assertEqual(tuple(encoded.shape), (2, 3, model.config.d_model))
        flat = _address_hidden(model, ids.reshape(-1)).reshape_as(encoded)
        self.assertTrue(torch.equal(encoded, flat))

    def test_exact_chain_metric_rejects_correct_final_answer_after_early_constant(self):
        program = {
            "query_variable": 10, "path": [10, 11, 12], "target": 30,
            "records": [(10, 6, 11), (11, 6, 12), (12, 6, 30)],
        }
        # The final token happens to be correct, but the model emitted it at hop 1.
        metrics = _candidate_trace_metrics(
            [program], [[{"query": 10, "top1_lhs": 10, "predicted_next": 30}]],
            ["terminal_constant"],
        )
        self.assertEqual(metrics["exact_chain_success_rate"], 0.0)
        self.assertEqual(metrics["early_constant_termination_rate"], 1.0)
        self.assertEqual(metrics["per_hop"][0]["next_token_accuracy"], 0.0)
        self.assertEqual(metrics["per_hop"][1]["hop_execution_rate"], 0.0)

    def test_exact_chain_metric_accepts_only_complete_correct_trace(self):
        program = {
            "query_variable": 10, "path": [10, 11, 12], "target": 30,
            "records": [(10, 6, 11), (11, 6, 12), (12, 6, 30)],
        }
        trace = [
            {"query": 10, "top1_lhs": 10, "predicted_next": 11},
            {"query": 11, "top1_lhs": 11, "predicted_next": 12},
            {"query": 12, "top1_lhs": 12, "predicted_next": 30},
        ]
        metrics = _candidate_trace_metrics([program], [trace], ["terminal_constant"])
        self.assertEqual(metrics["exact_chain_success_rate"], 1.0)
        self.assertTrue(all(h["hop_execution_rate"] == 1.0 for h in metrics["per_hop"]))
        trace_rows = metrics["per_program_traces"][0]["detailed_trace"]
        self.assertEqual(
            [(row["query"], row["top1_lhs"], row["predicted_rhs"], row["gold_rhs"])
             for row in trace_rows],
            [(10, 10, 11, 11), (11, 11, 12, 12), (12, 12, 30, 30)],
        )
        self.assertTrue(all(row["next_token_correct"] for row in trace_rows))

    def test_scientific_gate_exit_code_fails_closed(self):
        self.assertEqual(acceptance_exit_code({"failed_acceptance_gates": []}), 0)
        self.assertEqual(acceptance_exit_code({"failed_acceptance_gates": ["accuracy"]}), 1)
        with self.assertRaises(ValueError):
            acceptance_exit_code({"acceptance_gates": {"accuracy": False}})


if __name__ == "__main__":
    unittest.main()
