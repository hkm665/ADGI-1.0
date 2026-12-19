import random
import unittest
from unittest import mock
import torch
from torch import nn

from scripts.context_unseen_symbol_kv_binding import (
    TRAIN_IDS, EVAL_SEEN_IDS, HELDOUT_IDS, CONSTANT_IDS, CopyKVReader, build_schedule,
    make_program, resolve, train, predict, step, copy_distribution_logits,
    _address_mass_audit, _module_state_digest, _tensor_bytes, _mean_present, evaluate,
)

class UnseenSymbolKVBindingTests(unittest.TestCase):
    def test_module_state_digest_changes_after_one_ulp_parameter_mutation(self):
        module = nn.Linear(2, 2, bias=False)
        before = _module_state_digest(module)
        with torch.no_grad():
            value = module.weight.view(-1)[0]
            module.weight.view(-1)[0] = torch.nextafter(
                value, torch.full_like(value, float("inf"))
            )
        self.assertNotEqual(before, _module_state_digest(module))

    def test_tensor_bytes_match_pytorch_reference_and_length_invariant_without_numpy(self):
        values = [
            torch.tensor([1, -2, 300], dtype=torch.int64),
            torch.tensor([0.25, -1.5], dtype=torch.float32),
            torch.tensor([0.25, -1.5], dtype=torch.bfloat16),
            torch.arange(12, dtype=torch.float32).reshape(3, 4)[:, ::2],
            torch.tensor(7, dtype=torch.int64),
            torch.empty((0, 3), dtype=torch.float32),
        ]
        for value in values:
            expected = bytes(
                value.detach().to(device="cpu").contiguous().reshape(-1)
                .view(torch.uint8).tolist()
            )
            with mock.patch.object(torch.Tensor, "numpy",
                                   side_effect=AssertionError("NumPy must not be used")):
                actual = _tensor_bytes(value)
            self.assertEqual(actual, expected)
            self.assertEqual(len(actual), value.numel() * value.element_size())

    def test_address_mass_audit_rejects_duplicate_lhs_and_unnormalized_mass(self):
        with self.assertRaises(ValueError):
            _address_mass_audit(
                [(11, 6, 60), (11, 6, 61)], 11, 60, {"11": 1.0}
            )
        with self.assertRaises(ValueError):
            _address_mass_audit(
                [(11, 6, 60), (12, 6, 60)], 11, 60,
                {"11": 0.2, "12": 0.7},
            )

    def test_evaluator_excludes_mass_when_model_query_deviates_from_oracle(self):
        program = make_program(random.Random(701), 3, HELDOUT_IDS)
        wrong_query = program["path"][1]
        distribution = {
            str(lhs): 1.0 / len(program["records"])
            for lhs, _relation, _rhs in program["records"]
        }
        trace = [{
            "query": wrong_query, "top1_lhs": wrong_query,
            "predicted_next": program["path"][1],
            "address_distribution_by_lhs": distribution,
            "top1_weight": 1.0 / len(program["records"]),
            "attention_entropy": 1.0,
        }]
        with mock.patch("scripts.context_unseen_symbol_kv_binding.predict",
                        return_value=(CONSTANT_IDS[0], trace)):
            row = evaluate(None, None, [program])[0]
        self.assertEqual(row["hops_reached"], 1)
        self.assertEqual(row["per_hop_executed"], [True, False, False])
        self.assertEqual(row["first_error_hop"], 1)
        self.assertEqual(row["first_record_error_hop"], 1)
        self.assertEqual(row["first_error_type"], "query_identity_error")
        self.assertEqual(row["per_hop_error_type"],
                         ["query_identity_error", "not_reached", "not_reached"])
        self.assertEqual(row["per_hop_gold_record_attention_mass"], [None, None, None])
        self.assertEqual(row["per_hop_same_rhs_distractor_attention_mass"], [None, None, None])

    def test_retrieval_top1_miss_with_correct_token_is_not_chain_error(self):
        program = make_program(random.Random(703), 2, HELDOUT_IDS)
        expected_query = program["path"][0]
        expected_next = program["path"][1]
        wrong_lhs = next(lhs for lhs, _relation, _rhs in program["records"]
                         if lhs != expected_query)
        distribution = {
            str(lhs): 1.0 / len(program["records"])
            for lhs, _relation, _rhs in program["records"]
        }
        trace = [{
            "query": expected_query, "top1_lhs": wrong_lhs,
            "predicted_next": expected_next,
            "address_distribution_by_lhs": distribution,
            "top1_weight": 1.0 / len(program["records"]),
            "attention_entropy": 1.0,
        }, {
            # Complete the second hop correctly so this test isolates the
            # first-hop retrieval miss instead of also testing early termination.
            "query": expected_next,
            "top1_lhs": expected_next,
            "predicted_next": program["target"],
            "address_distribution_by_lhs": distribution,
            "top1_weight": 1.0 / len(program["records"]),
            "attention_entropy": 1.0,
        }]
        with mock.patch("scripts.context_unseen_symbol_kv_binding.predict",
                        return_value=(program["target"], trace)):
            row = evaluate(None, None, [program])[0]
        self.assertFalse(row["per_hop_lhs_hit"][0])
        self.assertTrue(row["per_hop_token_correct"][0])
        self.assertEqual(row["per_hop_error_type"][0],
                         "retrieval_miss_token_correct")
        self.assertEqual(row["first_record_error_hop"], 1)
        self.assertIsNone(row["first_error_hop"])
        self.assertIsNone(row["first_error_type"])

    def test_unreached_hops_are_none_and_excluded_from_mass_aggregation(self):
        program = make_program(random.Random(702), 2, HELDOUT_IDS)
        expected_query = program["path"][0]
        expected_next = program["path"][1]
        distribution = {
            str(lhs): 1.0 / len(program["records"])
            for lhs, _relation, _rhs in program["records"]
        }
        trace = [{
            "query": expected_query, "top1_lhs": expected_query,
            "predicted_next": expected_next,
            "address_distribution_by_lhs": distribution,
            "top1_weight": 1.0 / len(program["records"]),
            "attention_entropy": 1.0,
        }]
        wrong_final = next(value for value in CONSTANT_IDS if value != program["target"])
        with mock.patch("scripts.context_unseen_symbol_kv_binding.predict",
                        return_value=(wrong_final, trace)):
            row = evaluate(None, None, [program])[0]
        self.assertEqual(row["hops_reached"], 1)
        self.assertEqual(row["per_hop_executed"], [True, False])
        self.assertEqual(row["per_hop_query_identity"], [True, None])
        self.assertEqual(row["per_hop_lhs_hit"], [True, None])
        self.assertEqual(row["per_hop_retrieval_given_correct_query"], [True, None])
        self.assertEqual(row["per_hop_token_correct"], [True, None])
        self.assertEqual(row["first_error_hop"], 2)
        self.assertEqual(row["first_error_type"], "early_termination")
        self.assertAlmostEqual(
            _mean_present(row["per_hop_gold_record_attention_mass"]),
            1.0 / len(program["records"]),
        )
        self.assertEqual(row["per_hop_gold_record_attention_mass"][1], None)

    def test_early_termination_is_first_error_only_when_final_answer_is_wrong(self):
        program = make_program(random.Random(74), 2, HELDOUT_IDS)
        trace = [{
            "query": program["path"][0],
            "top1_lhs": program["path"][0],
            "predicted_next": program["path"][1],
            "address_distribution_by_lhs": {
                str(lhs): 1.0 / len(program["records"])
                for lhs, _relation, _rhs in program["records"]
            },
            "top1_weight": 1.0 / len(program["records"]),
        }]
        with mock.patch("scripts.context_unseen_symbol_kv_binding.predict",
                        return_value=(program["target"], trace)):
            correct = evaluate(None, None, [program])[0]
        self.assertIsNone(correct["first_error_hop"])
        self.assertIsNone(correct["first_error_type"])
        wrong_final = next(value for value in CONSTANT_IDS if value != program["target"])
        with mock.patch("scripts.context_unseen_symbol_kv_binding.predict",
                        return_value=(wrong_final, trace)):
            wrong = evaluate(None, None, [program])[0]
        self.assertEqual(wrong["first_error_hop"], 2)
        self.assertEqual(wrong["first_error_type"], "early_termination")

    def test_paired_initialization_digest_includes_registered_buffers(self):
        left = nn.Linear(3, 2, bias=False)
        right = nn.Linear(3, 2, bias=False)
        right.load_state_dict(left.state_dict())
        left.register_buffer("running_state", torch.tensor([1.0, 2.0]))
        right.register_buffer("running_state", torch.tensor([1.0, 3.0]))
        self.assertNotEqual(_module_state_digest(left), _module_state_digest(right))

    def test_address_mass_audit_partitions_gold_duplicate_rhs_and_other_rhs(self):
        records = [(10, 6, 11), (11, 6, 60), (12, 6, 60), (13, 6, 61)]
        distribution = {"10": 0.1, "11": 0.2, "12": 0.6, "13": 0.1}
        audit = _address_mass_audit(records, expected_lhs=11, expected_rhs=60,
                                    distribution=distribution)
        self.assertAlmostEqual(audit["gold_record_attention_mass"], 0.2)
        self.assertAlmostEqual(audit["same_rhs_distractor_attention_mass"], 0.6)
        self.assertAlmostEqual(audit["other_rhs_attention_mass"], 0.2)
        self.assertAlmostEqual(audit["total_attention_mass"], 1.0)
        self.assertEqual(audit["same_rhs_distractor_record_count"], 1)

    def test_address_mass_audit_rejects_missing_or_wrong_gold_record(self):
        distribution = {"11": 1.0}
        with self.assertRaises(ValueError):
            _address_mass_audit([(12, 6, 60)], 11, 60, distribution)
        with self.assertRaises(ValueError):
            _address_mass_audit([(11, 6, 61)], 11, 60, distribution)

    def test_paired_training_records_identical_initial_transformer_digest(self):
        schedule, _ = build_schedule(31415, 2)
        _, identity_evidence, _ = train(31415, schedule, "identity")
        _, orthogonal_evidence, _ = train(31415, schedule, "independent_orthogonal")
        self.assertEqual(identity_evidence["initial_model_sha256"],
                         orthogonal_evidence["initial_model_sha256"])
        self.assertEqual(identity_evidence["training_rng_state_sha256"],
                         orthogonal_evidence["training_rng_state_sha256"])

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


    def test_copy_distribution_aggregates_duplicate_rhs_mass_exactly(self):
        weights = torch.tensor([[0.10, 0.20, 0.30, 0.40]], dtype=torch.float64)
        rhs = torch.tensor([[22, 23, 22, 60]], dtype=torch.long)
        logits, probs = copy_distribution_logits(weights, rhs, vocab_size=64)
        expected = torch.zeros((1, 64), dtype=torch.float64)
        expected[0, 22] = 0.40
        expected[0, 23] = 0.20
        expected[0, 60] = 0.40
        self.assertTrue(torch.allclose(probs, expected, atol=1e-12, rtol=0))
        self.assertTrue(torch.allclose(logits.softmax(-1), expected, atol=1e-12, rtol=0))
        self.assertTrue(torch.isneginf(logits[0, 24]))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)

    def test_copy_distribution_preserves_query_key_and_temperature_gradients(self):
        torch.manual_seed(711)
        reader = CopyKVReader(32, "independent_orthogonal", 711)
        query = torch.randn(1, 32)
        lhs = torch.randn(1, 4, 32)
        rhs = torch.tensor([[22, 23, 22, 60]], dtype=torch.long)
        mask = torch.ones((1, 4), dtype=torch.bool)
        logits, _ = reader(query, lhs, rhs, mask)
        loss = torch.nn.functional.nll_loss(
            torch.log_softmax(logits, dim=-1), torch.tensor([23])
        )
        loss.backward()
        for parameter in (reader.query.weight, reader.key.weight, reader.log_temperature):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0)

    def test_initial_snapshots_do_not_alias_trained_parameters(self):
        schedule, _ = build_schedule(2718, 2)
        (model, reader), _, (initial_model, initial_reader) = train(
            2718, schedule, "independent_orthogonal"
        )
        initial_values = {
            "model": [p.detach().clone() for p in initial_model.parameters()],
            "reader": [p.detach().clone() for p in initial_reader.parameters()],
        }
        for trained, initial in ((model, initial_model), (reader, initial_reader)):
            for trained_parameter, initial_parameter in zip(trained.parameters(), initial.parameters()):
                self.assertNotEqual(trained_parameter.data_ptr(), initial_parameter.data_ptr())
        for before, after in zip(initial_values["model"], initial_model.parameters()):
            self.assertTrue(torch.equal(before, after.detach()))
        for before, after in zip(initial_values["reader"], initial_reader.parameters()):
            self.assertTrue(torch.equal(before, after.detach()))

    def test_orthogonal_initialization_is_not_identity(self):
        reader = CopyKVReader(32, "independent_orthogonal", 17)
        self.assertFalse(torch.equal(reader.query.weight, torch.eye(32)))
        self.assertFalse(torch.equal(reader.key.weight, torch.eye(32)))

    def test_empty_conditional_metric_is_reported_as_null(self):
        self.assertIsNone(_mean_present([]))
        self.assertIsNone(_mean_present(value for value in [None, None]))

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
