import random
import unittest
from unittest import mock
import torch
from torch import nn

from scripts.context_shared_metric_unseen_symbol import (
    AddressReader, MODES, train_one, build_schedule, HELDOUT_IDS,
    _record_batch, _paired_address_equivariance, _digest, _tensor_bytes, _module_digest,
    _classify_hop_error, _symmetric_address_state, step, evaluate,
    _meets_execution_coverage, _query_representation_audit,
    _separate_diagnostic_mode_gates,
)
from scripts.context_unseen_symbol_kv_binding import build_model, query_state


class SharedMetricUnseenSymbolTests(unittest.TestCase):
    def test_asymmetric_negative_controls_are_diagnostic_not_acceptance_gates(self):
        gates = {
            "fixed_identity_unseen_accuracy_all_seed_depths": False,
            "shared_learnable_unseen_per_hop_query_identity": False,
            "independent_orthogonal_unseen_per_hop_next_token": False,
            "fixed_identity_symmetric_encoder_unseen_accuracy_all_seed_depths": True,
            "fixed_identity_symmetric_encoder_unseen_per_hop_query_identity": True,
            "fixed_identity_raw_encoder_unseen_accuracy_all_seed_depths": True,
            "fixed_identity_raw_encoder_unseen_per_hop_next_token": True,
            "fixed_identity_model_updates": True,
        }
        acceptance, diagnostic = _separate_diagnostic_mode_gates(
            gates, ("fixed_identity", "shared_learnable", "independent_orthogonal"))
        self.assertEqual(set(diagnostic), {
            "fixed_identity_unseen_accuracy_all_seed_depths",
            "shared_learnable_unseen_per_hop_query_identity",
            "independent_orthogonal_unseen_per_hop_next_token",
        })
        self.assertTrue(all(not value for value in diagnostic.values()))
        self.assertTrue(all(acceptance.values()))
        self.assertIn("fixed_identity_model_updates", acceptance)
        self.assertIn("fixed_identity_symmetric_encoder_unseen_accuracy_all_seed_depths", acceptance)
        self.assertIn("fixed_identity_symmetric_encoder_unseen_per_hop_query_identity", acceptance)
        self.assertIn("fixed_identity_raw_encoder_unseen_accuracy_all_seed_depths", acceptance)
        self.assertIn("fixed_identity_raw_encoder_unseen_per_hop_next_token", acceptance)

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

    def test_unexecuted_hops_are_none_and_reported_as_unmeasured(self):
        program = {
            "query_variable": 10,
            "path": [10, 11, 12],
            "target": 60,
            "records": [(10, 6, 11), (11, 6, 12), (12, 6, 60)],
        }
        trace = [{
            "query": 10,
            "top1_lhs": 10,
            "predicted_next": 11,
            "address_distribution_by_lhs": {"10": 1.0, "11": 0.0, "12": 0.0},
        }]
        with mock.patch(
            "scripts.context_shared_metric_unseen_symbol.predict",
            return_value=(60, trace),
        ):
            rows = evaluate(nn.Identity(), nn.Identity(), [program])
        self.assertEqual(rows[0]["per_hop_query_identity"], [True, None, None])
        self.assertEqual(rows[0]["per_hop_lhs_hit"], [True, None, None])
        self.assertEqual(rows[0]["per_hop_token_correct"], [True, None, None])
        self.assertEqual(rows[0]["per_hop_error_type"][1:], [
            "early_termination", "early_termination",
        ])

    def test_query_representation_audit_exposes_exact_per_symbol_decomposition(self):
        model = build_model(1729).eval()
        audit = _query_representation_audit(model)
        ids = torch.tensor(HELDOUT_IDS, dtype=torch.long)
        embedding = model.token_embedding(ids)
        prompt = torch.stack((torch.ones_like(ids), torch.full_like(ids, 2),
                              ids, torch.full_like(ids, 3)), dim=1)
        hidden = model.forward_layer_range(
            model.token_embedding(prompt), layer_start=0, layer_end=1
        )["hidden_states"][:, 3]
        contextual = 0.1 * hidden
        combined = embedding + contextual
        self.assertEqual(audit["heldout_symbol_ids"], list(HELDOUT_IDS))
        self.assertEqual(len(audit["context_to_combined_norm_ratio_by_symbol"]), len(HELDOUT_IDS))
        self.assertTrue(torch.allclose(
            torch.tensor(audit["context_to_combined_norm_ratio_by_symbol"]),
            contextual.norm(dim=-1) / combined.norm(dim=-1).clamp_min(1e-12),
        ))
        self.assertTrue(torch.allclose(
            torch.tensor(audit["embedding_context_cosine_by_symbol"]),
            torch.nn.functional.cosine_similarity(embedding, contextual, dim=-1),
        ))


    def test_unmeasured_and_low_execution_coverage_fail_closed(self):
        self.assertFalse(_meets_execution_coverage(None))
        self.assertFalse(_meets_execution_coverage(0.0))
        self.assertFalse(_meets_execution_coverage(0.949))
        self.assertTrue(_meets_execution_coverage(0.95))

    def test_module_digest_changes_after_one_ulp_parameter_mutation(self):
        module = nn.Linear(2, 2, bias=False)
        before = _module_digest(module)
        with torch.no_grad():
            value = module.weight.view(-1)[0]
            module.weight.view(-1)[0] = torch.nextafter(
                value, torch.full_like(value, float("inf"))
            )
        self.assertNotEqual(before, _module_digest(module))

    def test_module_digest_includes_registered_buffers(self):
        left = nn.Linear(3, 2, bias=False)
        right = nn.Linear(3, 2, bias=False)
        right.load_state_dict(left.state_dict())
        left.register_buffer("running_state", torch.tensor([1.0, 2.0]))
        right.register_buffer("running_state", torch.tensor([1.0, 3.0]))
        self.assertNotEqual(_module_digest(left), _module_digest(right))

    def test_digest_does_not_require_numpy_and_matches_expected_bytes(self):
        values = {
            "int64": torch.tensor([1, -2, 300], dtype=torch.int64),
            "float32": torch.tensor([0.25, -1.5], dtype=torch.float32),
            "bfloat16": torch.tensor([0.25, -1.5], dtype=torch.bfloat16),
            "noncontiguous": torch.arange(12, dtype=torch.float32).reshape(3, 4)[:, ::2],
            "scalar": torch.tensor(7, dtype=torch.int64),
            "empty": torch.empty((0, 3), dtype=torch.float32),
        }
        for name, value in values.items():
            expected = bytes(
                value.detach().to(device="cpu").contiguous().reshape(-1)
                .view(torch.uint8).tolist()
            )
            with self.subTest(name=name):
                with mock.patch.object(torch.Tensor, "numpy",
                                       side_effect=AssertionError("NumPy must not be used")):
                    digest = _digest([(name, value)])
                    raw = _tensor_bytes(value)
                self.assertEqual(len(digest), 64)
                self.assertEqual(raw, expected)
                self.assertEqual(len(raw), value.numel() * value.element_size())

    def test_symmetric_address_encoder_uses_identical_query_and_key_mapping(self):
        model = build_model(8675309).eval()
        lhs_ids = torch.tensor([[10, 42, 11]], dtype=torch.long)
        key_states = _symmetric_address_state(model, lhs_ids)
        query_state_for_heldout = query_state(model, torch.tensor([42], dtype=torch.long))
        self.assertTrue(torch.equal(key_states[0, 1], query_state_for_heldout[0]))

    def test_symmetric_identity_reader_selects_matching_heldout_lhs(self):
        model = build_model(8675309).eval()
        reader = AddressReader(32, "fixed_identity_symmetric_encoder", 8675309).eval()
        records = [(10, 6, 60), (42, 6, 61), (11, 6, 62)]
        _prediction, diagnostic = step(model, reader, 42, records)
        self.assertEqual(diagnostic["top1_lhs"], 42)

    def test_raw_identity_reader_selects_matching_heldout_lhs(self):
        model = build_model(8675309).eval()
        reader = AddressReader(32, "fixed_identity_raw_encoder", 8675309).eval()
        records = [(10, 6, 60), (42, 6, 61), (11, 6, 62)]
        _prediction, diagnostic = step(model, reader, 42, records)
        self.assertEqual(diagnostic["top1_lhs"], 42)

    def test_symmetric_encoder_reader_is_frozen_and_heldout_rows_remain_frozen(self):
        schedule, _ = build_schedule(2718, 2)
        (_model, reader), evidence, _ = train_one(
            2718, schedule, "fixed_identity_symmetric_encoder")
        self.assertEqual(evidence["reader_changed_parameter_count"], 0)
        self.assertTrue(evidence["heldout_embedding_rows_unchanged"])
        self.assertFalse(reader.shared_projection.weight.requires_grad)

    def test_shared_learnable_projection_is_the_same_module_for_query_and_key(self):
        reader = AddressReader(32, "shared_learnable", 17)
        self.assertIs(reader.query_projection, reader.key_projection)
        self.assertIs(reader.shared_projection, reader.query_projection)

    def test_fixed_identity_reader_is_fully_frozen(self):
        reader = AddressReader(32, "fixed_identity", 17)
        self.assertFalse(reader.shared_projection.weight.requires_grad)
        self.assertFalse(reader.log_temperature.requires_grad)
        self.assertEqual(len(list(reader.parameters())), 2)
        self.assertEqual(len({id(p) for p in reader.parameters()}), 2)

    def test_score_temperature_is_frozen_and_matched_across_all_arms(self):
        for mode in MODES:
            reader = AddressReader(32, mode, 17)
            self.assertFalse(reader.log_temperature.requires_grad)
            self.assertEqual(float(reader.log_temperature.detach()), 2.5)

    def test_independent_arm_has_distinct_query_and_key_projections(self):
        reader = AddressReader(32, "independent_orthogonal", 17)
        self.assertIsNot(reader.query_projection, reader.key_projection)

    def test_shared_reader_is_permutation_equivariant_and_copy_invariant(self):
        torch.manual_seed(19)
        query = torch.randn(1, 32)
        lhs = torch.randn(1, 4, 32)
        rhs = torch.tensor([[22, 23, 24, 60]])
        mask = torch.ones((1, 4), dtype=torch.bool)
        order = torch.tensor([2, 0, 3, 1])
        for mode in MODES:
            reader = AddressReader(32, mode, 19).eval()
            logits_a, weights_a = reader(query, lhs, rhs, mask)
            logits_b, weights_b = reader(query, lhs[:, order], rhs[:, order], mask[:, order])
            self.assertTrue(torch.allclose(logits_a, logits_b, atol=1e-6, rtol=0))
            restored = torch.empty_like(weights_b)
            restored[:, order] = weights_b
            self.assertTrue(torch.allclose(weights_a, restored, atol=1e-6, rtol=0))

    def test_logical_address_distribution_is_compared_across_permuted_record_orders(self):
        rows = [
            {"order_trace": [{"address_distribution_by_lhs": {"10": 0.7, "11": 0.3}}]},
            {"order_trace": [{"address_distribution_by_lhs": {"11": 0.3, "10": 0.7}}]},
        ]
        rate, maximum_delta = _paired_address_equivariance(rows)
        self.assertEqual(rate, 1.0)
        self.assertEqual(maximum_delta, 0.0)

    def test_logical_address_distribution_equivariance_detects_position_shortcut(self):
        rows = [
            {"order_trace": [{"address_distribution_by_lhs": {"10": 0.7, "11": 0.3}}]},
            {"order_trace": [{"address_distribution_by_lhs": {"11": 0.7, "10": 0.3}}]},
        ]
        rate, maximum_delta = _paired_address_equivariance(rows)
        self.assertEqual(rate, 0.0)
        self.assertAlmostEqual(maximum_delta, 0.4)

    def test_training_preserves_heldout_embedding_rows_and_updates_shared_projection(self):
        schedule, _ = build_schedule(2718, 4)
        (_, reader), evidence, _ = train_one(2718, schedule, "shared_learnable")
        self.assertTrue(evidence["heldout_embedding_rows_unchanged"])
        self.assertGreater(evidence["changed_parameter_count"], 0)
        self.assertGreater(evidence["reader_changed_parameter_count"], 0)
        self.assertGreater(float(reader.shared_projection.weight.grad.abs().sum()) if reader.shared_projection.weight.grad is not None else 0.0, 0.0)

    def test_fixed_identity_reader_does_not_update(self):
        schedule, _ = build_schedule(1729, 3)
        (_, reader), evidence, _ = train_one(1729, schedule, "fixed_identity")
        self.assertEqual(evidence["reader_changed_parameter_count"], 0)
        self.assertFalse(reader.shared_projection.weight.requires_grad)

    def test_same_seed_arms_start_from_same_transformer_parameters(self):
        schedule, _ = build_schedule(31415, 2)
        evidence = []
        for mode in MODES:
            _, ev, _ = train_one(31415, schedule, mode)
            evidence.append(ev["initial_model_sha256"])
        self.assertEqual(len(set(evidence)), 1)
        rng_evidence = []
        for mode in MODES:
            _, ev, _ = train_one(31415, schedule, mode)
            rng_evidence.append(ev["training_rng_state_sha256"])
        self.assertEqual(len(set(rng_evidence)), 1)


if __name__ == "__main__":
    unittest.main()
