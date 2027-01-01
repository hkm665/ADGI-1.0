import unittest

from scripts.experiment_bapl_three_policy_disjoint import _rank_policies
from scripts.bapl_synthetic_partitions import build_synthetic_bapl_partitions


class ThreePolicyDisjointTests(unittest.TestCase):
    def test_four_data_roles_are_document_disjoint(self):
        parts = build_synthetic_bapl_partitions(42424)
        groups = [set(group) for group in parts]
        for index, group in enumerate(groups):
            self.assertTrue(group)
            for other in groups[index + 1:]:
                self.assertFalse(group & other)

    def test_hybrid_ranking_combines_compression_and_predictive_order(self):
        rows = [
            {"phrase": "A", "net_serialized_bytes_saved": 100, "predictive_nll_nats_per_byte": 4.0},
            {"phrase": "B", "net_serialized_bytes_saved": 80, "predictive_nll_nats_per_byte": 1.0},
            {"phrase": "C", "net_serialized_bytes_saved": 20, "predictive_nll_nats_per_byte": 2.0},
            {"phrase": "D", "net_serialized_bytes_saved": 10, "predictive_nll_nats_per_byte": 3.0},
        ]
        policies = _rank_policies(rows, [b"A", b"C"], [b"B", b"D"], 2)
        self.assertEqual(policies["compression-only"], ["A", "C"])
        self.assertEqual(policies["length-frequency-matched-control"], ["B", "D"])
        self.assertEqual(policies["hybrid-rank-sum"], ["B", "A"])

    def test_fixed_policy_candidates_must_have_valid_predictive_scores(self):
        rows = [
            {"phrase": "A", "net_serialized_bytes_saved": 100, "predictive_nll_nats_per_byte": None},
            {"phrase": "B", "net_serialized_bytes_saved": 80, "predictive_nll_nats_per_byte": 1.0},
            {"phrase": "C", "net_serialized_bytes_saved": 20, "predictive_nll_nats_per_byte": 2.0},
        ]
        with self.assertRaisesRegex(RuntimeError, "valid predictive score"):
            _rank_policies(rows, [b"A"], [b"B"], 1)


if __name__ == "__main__":
    unittest.main()
