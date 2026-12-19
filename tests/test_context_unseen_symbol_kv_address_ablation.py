import random
import unittest
import torch

from scripts.context_unseen_symbol_kv_address_ablation import (
    TRAIN_IDS, EVAL_SEEN_IDS, HELDOUT_IDS, CopyKVReader, build_schedule,
    make_program, gold_record_indices_for_queries, train, evaluate,
    _classify_hop_error, _meets_execution_coverage,
)

class AddressSupervisionAblationTests(unittest.TestCase):
    def test_gold_record_indices_selects_exact_matching_lhs(self):
        lhs = torch.tensor([[10, 12, 11], [22, 20, 21]])
        queries = torch.tensor([11, 22])
        self.assertEqual(gold_record_indices_for_queries(lhs, queries).tolist(), [2, 0])

    def test_gold_record_indices_rejects_missing_or_duplicate_lhs(self):
        with self.assertRaises(ValueError):
            gold_record_indices_for_queries(torch.tensor([[10, 11, 12]]), torch.tensor([13]))
        with self.assertRaises(ValueError):
            gold_record_indices_for_queries(torch.tensor([[10, 11, 11]]), torch.tensor([11]))

    def test_paired_arms_start_from_bitwise_identical_initialization(self):
        schedule, digest = build_schedule(1729, 1)
        (_, control_reader), control_ev, (control_model0, control_reader0) = train(
            1729, schedule, "independent_orthogonal", address_loss_weight=0.0)
        (_, candidate_reader), candidate_ev, (candidate_model0, candidate_reader0) = train(
            1729, schedule, "independent_orthogonal", address_loss_weight=1.0)
        self.assertGreater(control_ev["changed_parameter_count"], 0)
        self.assertGreater(candidate_ev["changed_parameter_count"], 0)
        self.assertGreater(candidate_ev["address_loss_mean"], 0.0)
        self.assertIsNone(control_ev["address_loss_mean"])
        self.assertEqual(digest, build_schedule(1729, 1)[1])
        for a, b in zip(control_model0.parameters(), candidate_model0.parameters()):
            self.assertTrue(torch.equal(a, b))
        for a, b in zip(control_reader0.parameters(), candidate_reader0.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(any(
            not torch.equal(a, b)
            for a, b in zip(control_reader.parameters(), candidate_reader.parameters())
        ))

    def test_error_attribution_separates_record_miss_from_chain_failure(self):
        self.assertEqual(_classify_hop_error(
            executed=True, query_ok=True, record_top1_ok=False, token_ok=True),
            "record_top1_miss_with_correct_token")
        self.assertEqual(_classify_hop_error(
            executed=True, query_ok=True, record_top1_ok=False, token_ok=False),
            "record_retrieval_error_with_wrong_token")
        self.assertEqual(_classify_hop_error(
            executed=True, query_ok=False, record_top1_ok=False, token_ok=False),
            "query_propagation_error")
        self.assertEqual(_classify_hop_error(
            executed=True, query_ok=True, record_top1_ok=True, token_ok=False),
            "token_output_error")
        self.assertEqual(_classify_hop_error(executed=False), "early_termination")

    def test_query_misaligned_hop_has_no_gold_attention_mass(self):
        from unittest import mock
        import scripts.context_unseen_symbol_kv_address_ablation as experiment
        program = make_program(random.Random(91), 2, HELDOUT_IDS)
        records = program["records"]
        wrong_query = next(value for value in HELDOUT_IDS
                           if value != program["path"][1])
        trace = [
            {"query": program["path"][0], "top1_lhs": program["path"][0],
             "predicted_next": program["path"][1],
             "record_attention": [1.0 / len(records)] * len(records)},
            {"query": wrong_query, "top1_lhs": wrong_query,
             "predicted_next": program["target"],
             "record_attention": [1.0 / len(records)] * len(records)},
        ]
        with mock.patch.object(experiment, "predict",
                               return_value=(program["target"], trace)):
            rows = evaluate(None, None, [program])
        self.assertIsNotNone(rows[0]["per_hop_gold_record_attention_mass"][0])
        self.assertIsNone(rows[0]["per_hop_gold_record_attention_mass"][1])
        self.assertTrue(rows[0]["per_hop_lhs_hit"][1])
        self.assertIsNone(rows[0]["per_hop_retrieval_given_correct_query"][1])
        self.assertEqual(rows[0]["per_hop_error_type"][1], "query_propagation_error")

    def test_execution_coverage_gate_fails_closed_below_95_percent(self):
        self.assertFalse(_meets_execution_coverage(None))
        self.assertFalse(_meets_execution_coverage(0.0))
        self.assertFalse(_meets_execution_coverage(0.949))
        self.assertTrue(_meets_execution_coverage(0.95))
        self.assertTrue(_meets_execution_coverage(1.0))

    def test_unreached_hops_are_none_and_excluded_from_aggregation(self):
        from unittest import mock
        import scripts.context_unseen_symbol_kv_address_ablation as experiment
        program = make_program(random.Random(73), 2, HELDOUT_IDS)
        trace = [{
            "query": program["path"][0],
            "top1_lhs": program["path"][0],
            "predicted_next": program["path"][1],
            "record_attention": [1.0 / len(program["records"])] * len(program["records"]),
        }]
        with mock.patch.object(experiment, "predict",
                               return_value=(program["target"], trace)):
            rows = evaluate(None, None, [program])
        self.assertEqual(rows[0]["per_hop_query_identity"], [True, None])
        self.assertEqual(rows[0]["per_hop_lhs_hit"], [True, None])
        self.assertEqual(rows[0]["per_hop_token_correct"], [True, None])
        self.assertEqual(rows[0]["per_hop_error_type"][1], "early_termination")

    def test_early_termination_is_first_error_only_when_final_answer_is_wrong(self):
        from unittest import mock
        import scripts.context_unseen_symbol_kv_address_ablation as experiment
        program = make_program(random.Random(74), 2, HELDOUT_IDS)
        trace = [{
            "query": program["path"][0],
            "top1_lhs": program["path"][0],
            "predicted_next": program["path"][1],
            "record_attention": [1.0 / len(program["records"])] * len(program["records"]),
        }]
        with mock.patch.object(experiment, "predict",
                               return_value=(program["target"], trace)):
            correct_rows = evaluate(None, None, [program])
        self.assertIsNone(correct_rows[0]["first_error_hop"])
        with mock.patch.object(experiment, "predict",
                               return_value=(program["target"] + 100, trace)):
            wrong_rows = evaluate(None, None, [program])
        self.assertEqual(wrong_rows[0]["first_error_hop"], 2)
        self.assertEqual(wrong_rows[0]["first_error_type"], "early_termination")

    def test_eval_reports_gold_record_attention_mass(self):
        from scripts.context_unseen_symbol_kv_address_ablation import build_model
        model = build_model(2718).eval()
        reader = CopyKVReader(model.config.d_model, "independent_orthogonal", 2718).eval()
        program = make_program(random.Random(55), 3, HELDOUT_IDS)
        rows = evaluate(model, reader, [program])
        self.assertEqual(len(rows[0]["per_hop_gold_record_attention_mass"]), 3)
        masses = rows[0]["per_hop_gold_record_attention_mass"]
        observed = [mass for mass in masses if mass is not None]
        self.assertTrue(observed)
        for mass in observed:
            self.assertGreaterEqual(mass, 0.0)
            self.assertLessEqual(mass, 1.0)
        self.assertTrue(all(mass is None or 0.0 <= mass <= 1.0 for mass in masses))

if __name__ == "__main__":
    unittest.main()
