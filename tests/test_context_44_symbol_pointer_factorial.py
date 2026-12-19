import unittest

from scripts import context_44_symbol_pointer_factorial as experiment


class Frozen44SymbolPointerFactorialTests(unittest.TestCase):
    def test_confirmatory_seeds_are_new_and_disjoint_from_exploratory_runs(self):
        exploratory = {
            1729, 2718, 3141, 5772, 8191,
            31415, 42424, 65537,
        }
        self.assertEqual(len(experiment.SEEDS), 10)
        self.assertEqual(len(set(experiment.SEEDS)), 10)
        self.assertTrue(set(experiment.SEEDS).isdisjoint(exploratory))

    def test_paired_symmetry_comparison_matches_same_query_and_projection(self):
        rows = []
        for query_encoder in ("ctx", "raw"):
            for record_encoder in ("ctx", "raw"):
                for projection in experiment.PROJECTIONS:
                    rows.append({
                        "arm": [query_encoder, record_encoder, projection],
                        "acceptance_gates": {
                            "heldout_global_margin_positive_36_of_36": (
                                query_encoder == record_encoder
                            )
                        },
                    })
        result = experiment._paired_symmetry_comparison(rows)
        self.assertEqual(result["matched_win_count"], 6)
        self.assertEqual(result["asymmetric_win_count"], 0)
        self.assertEqual(result["tie_count"], 0)
        self.assertEqual(result["seed_direction"], "matched")
        self.assertEqual(len(result["comparisons"]), 6)

    def test_confirmatory_sign_gate_uses_independent_seed_units(self):
        rows = [
            {"seed": i, "symmetry_comparison": {
                "seed_direction": "matched",
                "matched_win_count": 4,
                "asymmetric_win_count": 0,
                "tie_count": 2,
            }}
            for i in range(7)
        ] + [
            {"seed": i, "symmetry_comparison": {
                "seed_direction": "tie",
                "matched_win_count": 3,
                "asymmetric_win_count": 0,
                "tie_count": 3,
            }}
            for i in range(7, 10)
        ]
        result = experiment._symmetry_summary(rows)
        self.assertTrue(result["confirmatory_gate_pass"])
        self.assertEqual(result["positive_seed_count"], 7)
        self.assertEqual(result["negative_seed_count"], 0)
        self.assertAlmostEqual(result["one_sided_exact_sign_test_p"], 1 / 128)

        rows[6]["symmetry_comparison"]["seed_direction"] = "asymmetric"
        result = experiment._symmetry_summary(rows)
        self.assertFalse(result["confirmatory_gate_pass"])
        self.assertEqual(result["negative_seed_count"], 1)

    def test_frozen_inventory_is_exact_and_disjoint(self):
        data = experiment.build_seed_data(1729)
        audit = experiment._inventory_audit(data)
        self.assertTrue(all(audit.values()))
        self.assertEqual(len(experiment.ALL_PAIRS), 44)
        self.assertEqual(len(experiment.TRAIN_PAIRS), 32)
        self.assertEqual(len(experiment.HELDOUT_PAIRS), 12)
        self.assertEqual(len(experiment.TRAIN_KEYS), 96)
        self.assertEqual(len(experiment.HELDOUT_KEYS), 36)
        self.assertEqual(len(experiment.ALL_KEYS), 132)
        self.assertTrue(set(experiment.TRAIN_PAIRS).isdisjoint(experiment.HELDOUT_PAIRS))

    def test_query_record_factor_and_slot_token_namespaces_are_disjoint(self):
        data = experiment.build_seed_data(2718)
        query = experiment._prompt_ids(
            experiment.TRAIN_KEYS, "query", data["query_maps"]
        ).reshape(-1).tolist()
        record = experiment._prompt_ids(
            experiment.TRAIN_KEYS, "record", data["record_maps"]
        ).reshape(-1).tolist()
        controls = {
            experiment.BOS_ID, experiment.SEP_ID,
            experiment.QUERY_ROLE_ID, experiment.RECORD_ROLE_ID,
        }
        self.assertTrue(
            (set(query) - controls).isdisjoint(set(record) - controls)
        )
        self.assertTrue(set(data["rhs_map"].values()).isdisjoint(set(query) | set(record)))

    def test_rhs_mapping_is_bijective_and_every_slot_shares_lhs(self):
        data = experiment.build_seed_data(3141)
        self.assertEqual(len(set(data["rhs_map"].values())), 132)
        for a, b in experiment.ALL_PAIRS:
            values = {
                data["rhs_map"][(a, b, slot)]
                for slot in range(experiment.SLOT_COUNT)
            }
            self.assertEqual(len(values), 3)

    def test_ten_seed_twenty_test_bonferroni_thresholds(self):
        alpha = 0.0025
        tail = experiment._one_sided_binomial_tail
        # 10 seeds x 2 negative-control families => 20 tests at family-wise 0.05.
        self.assertLess(tail(4, 36, 1 / 132), alpha)
        self.assertGreater(tail(3, 36, 1 / 132), alpha)
        self.assertLess(tail(21, 36, 1 / 3), alpha)
        self.assertGreater(tail(20, 36, 1 / 3), alpha)

    def test_artifact_records_ten_seed_negative_control_multiplicity(self):
        result = experiment.run(steps=1, seeds=(10007,), include_negative_control=True)
        contract = result["protocol"]["negative_control_multiplicity"]
        self.assertEqual(contract["tests"], 20)
        self.assertEqual(contract["bonferroni_alpha_per_test"], 0.0025)
        self.assertEqual(contract["global_132_way_accept_at_most_hits"], 3)
        self.assertEqual(contract["same_lhs_3_way_accept_at_most_hits"], 20)
        negative = result["per_seed"][0]["label_shuffle_negative_control"]
        self.assertEqual(negative["global_132_way"]["bonferroni_alpha_per_test"], 0.0025)
        self.assertEqual(negative["same_lhs_3_way"]["bonferroni_alpha_per_test"], 0.0025)

    def test_tensor_digest_supports_scalar_parameters(self):
        digest = experiment._tensor_digest(experiment.torch.tensor(0.0))
        self.assertEqual(len(digest), 64)

    def test_derangements_have_no_fixed_points(self):
        values = list(range(132))
        mapping = experiment._derangement(values, __import__("random").Random(9))
        self.assertEqual(set(mapping), set(values))
        self.assertEqual(set(mapping.values()), set(values))
        self.assertTrue(all(mapping[value] != value for value in values))

    def test_one_step_smoke_emits_all_twelve_factorial_arms(self):
        result = experiment.run(
            steps=1, seeds=(1729,), include_negative_control=False
        )
        self.assertEqual(len(result["per_seed"]), 1)
        rows = result["per_seed"][0]["arms"]
        schedule = result["per_seed"][0]["training_schedule"]
        self.assertEqual(len(schedule), 1)
        self.assertEqual(sorted(schedule[0]["query_order"]), list(range(96)))
        self.assertEqual(sorted(schedule[0]["candidate_order"]), list(range(96)))
        self.assertEqual(len(rows), 12)
        self.assertEqual(
            {tuple(row["arm"]) for row in rows},
            set(experiment.ARMS),
        )
        self.assertEqual(
            len(result["per_seed"][0]["symmetry_comparison"]["comparisons"]), 6
        )
        for row in rows:
            self.assertEqual(row["training"]["per_step_train_only_audit_pass_count"], 1)
            self.assertTrue(row["training"]["per_step_train_only_audit_all_pass"])
            self.assertIn("record_value_derangement", row["controls"])
            self.assertIn("record_key_permutation", row["controls"])
            self.assertEqual(
                row["candidate_order"]["base"]["global_margin_denominator"], 36
            )


if __name__ == "__main__":
    unittest.main()
