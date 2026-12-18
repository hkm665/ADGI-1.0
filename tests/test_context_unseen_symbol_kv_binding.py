import random
import unittest
import torch

from scripts.context_unseen_symbol_kv_binding import (
    TRAIN_IDS, EVAL_SEEN_IDS, HELDOUT_IDS, CONSTANT_IDS, CopyKVReader, build_schedule,
    make_program, resolve, train, predict, step,
)

class UnseenSymbolKVBindingTests(unittest.TestCase):
    def test_train_and_heldout_symbol_inventories_are_disjoint(self):
        self.assertFalse(set(TRAIN_IDS) & set(HELDOUT_IDS))
        self.assertFalse(set(TRAIN_IDS) & set(CONSTANT_IDS))
        self.assertFalse(set(HELDOUT_IDS) & set(CONSTANT_IDS))

    def test_seen_and_heldout_evaluation_pools_have_equal_record_counts(self):
        self.assertEqual(len(EVAL_SEEN_IDS), len(HELDOUT_IDS))
        seen = make_program(random.Random(81), 4, EVAL_SEEN_IDS)
        unseen = make_program(random.Random(82), 4, HELDOUT_IDS)
        self.assertEqual(len(seen["records"]), len(unseen["records"]))

    def test_generator_builds_unique_lhs_chains_at_all_depths(self):
        for depth in range(1, 9):
            p = make_program(random.Random(100 + depth), depth, HELDOUT_IDS)
            answer, hops = resolve(p)
            self.assertEqual(answer, p["target"])
            self.assertEqual(hops, depth)
            self.assertEqual(len({r[0] for r in p["records"]}), len(HELDOUT_IDS))

    def test_copy_distribution_can_emit_never_trained_symbol(self):
        torch.manual_seed(7)
        reader = CopyKVReader(32, "identity", 7)
        query = torch.randn(1, 32)
        lhs = torch.randn(1, 3, 32)
        rhs = torch.tensor([[22, 23, 60]])
        logits, weights = reader(query, lhs, rhs, torch.ones(1, 3, dtype=torch.bool))
        self.assertEqual(logits.shape, (1, 64))
        self.assertTrue(torch.isfinite(logits[0, 22]))
        self.assertTrue(torch.isfinite(weights).all())

    def test_orthogonal_initialization_is_not_identity(self):
        reader = CopyKVReader(32, "independent_orthogonal", 17)
        self.assertFalse(torch.equal(reader.query.weight, torch.eye(32)))
        self.assertFalse(torch.equal(reader.key.weight, torch.eye(32)))

    def test_training_schedule_is_reproducible(self):
        a, ha = build_schedule(1729, 2)
        b, hb = build_schedule(1729, 2)
        self.assertEqual(a, b)
        self.assertEqual(ha, hb)

    def test_heldout_embedding_rows_remain_bitwise_frozen(self):
        schedule, _ = build_schedule(1729, 2)
        (_, _), evidence, (initial_model, initial_reader) = train(1729, schedule, "identity")
        self.assertFalse(initial_model.training)
        self.assertFalse(initial_reader.training)
        self.assertTrue(evidence["heldout_embedding_rows_unchanged"])
        self.assertGreater(evidence["changed_parameter_count"], 0)
        self.assertEqual(evidence["train_embedding_geometry_before"]["rank"], len(TRAIN_IDS))
        self.assertEqual(len(evidence["train_embedding_geometry_before"]["singular_values"]), len(TRAIN_IDS))
        self.assertGreater(evidence["train_embedding_geometry_before"]["condition_number"], 0)

    def test_inference_api_has_no_oracle_path_argument(self):
        import inspect
        self.assertEqual(list(inspect.signature(predict).parameters),
                         ["model", "reader", "query", "records"])

    def test_predict_accepts_only_query_and_records(self):
        from scripts.context_unseen_symbol_kv_binding import build_model
        model = build_model(1729).eval()
        reader = CopyKVReader(model.config.d_model, "identity", 1729).eval()
        p = make_program(random.Random(99), 2, HELDOUT_IDS)
        prediction, trace = predict(model, reader, p["query_variable"], p["records"])
        self.assertIsInstance(prediction, int)
        self.assertLessEqual(len(trace), 8)

    def test_evaluator_separates_query_error_from_record_lookup_error(self):
        from scripts.context_unseen_symbol_kv_binding import build_model, evaluate
        model = build_model(2718).eval()
        reader = CopyKVReader(model.config.d_model, "identity", 2718).eval()
        p = make_program(random.Random(1001), 3, HELDOUT_IDS)
        row = evaluate(model, reader, [p])[0]
        self.assertEqual(len(row["per_hop_query_identity"]), len(row["per_hop_lhs_hit"]))
        self.assertIn("per_hop_retrieval_given_correct_query", row)
        self.assertIsInstance(row["first_error_hop"], (int, type(None)))

if __name__ == "__main__":
    unittest.main()
