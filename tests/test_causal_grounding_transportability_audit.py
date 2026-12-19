import unittest

from scripts.causal_grounding_transportability_audit import (
    TransportabilityAuditError,
    audit_transportability,
)


def make_block(name, baseline, a, b, interaction):
    rows = []
    for has_a, has_b in ((0, 0), (1, 0), (0, 1), (1, 1)):
        utterance = " ".join(
            token for token, enabled in (("luma", has_a), ("nori", has_b)) if enabled
        )
        delta = baseline + a * has_a + b * has_b + interaction * has_a * has_b
        rows.append({
            "id": f"{name}-{has_a}{has_b}",
            "block": name,
            "utterance": utterance,
            "before": {"signal": 0.0},
            "after": {"signal": float(delta)},
            "randomized": True,
        })
    return rows


def dataset(source_blocks, target_block):
    return {
        "assignment_protocol": "declared_randomized_factorial",
        "max_interaction_order": 2,
        "training": [row for block in source_blocks for row in block],
        "holdout": target_block,
    }


class CausalTransportabilityAuditTests(unittest.TestCase):
    def test_stable_effects_transfer_across_blocks(self):
        source_a = make_block("source-a", 0, 2, 3, 1)
        source_b = make_block("source-b", 0, 2, 3, 1)
        target = make_block("target", 0, 2, 3, 1)
        report = audit_transportability(dataset([source_a, source_b], target))
        self.assertEqual(
            report["effect_transportability_status"],
            "effects_transportable_within_tolerance",
        )
        self.assertEqual(report["prediction_transfer_status"], "outcome_prediction_transferred")
        self.assertAlmostEqual(report["max_target_effect_shift"], 0.0)

    def test_baseline_shift_breaks_prediction_but_not_effect_transport(self):
        source_a = make_block("source-a", 0, 2, 3, 1)
        source_b = make_block("source-b", 0, 2, 3, 1)
        target = make_block("target", 5, 2, 3, 1)
        report = audit_transportability(dataset([source_a, source_b], target))
        self.assertEqual(
            report["effect_transportability_status"],
            "effects_transportable_within_tolerance",
        )
        self.assertEqual(report["prediction_transfer_status"], "outcome_prediction_transfer_failed")
        self.assertAlmostEqual(report["baseline_shift"], 5.0)

    def test_target_effect_change_is_detected(self):
        source_a = make_block("source-a", 0, 2, 3, 1)
        source_b = make_block("source-b", 0, 2, 3, 1)
        target = make_block("target", 0, 5, 3, 1)
        report = audit_transportability(dataset([source_a, source_b], target))
        self.assertEqual(report["effect_transportability_status"], "target_effect_shift_detected")
        self.assertAlmostEqual(report["target_effect_shift_from_source_mean"]["luma"], 3.0)

    def test_source_heterogeneity_makes_transfer_inconclusive(self):
        source_a = make_block("source-a", 0, 1, 3, 1)
        source_b = make_block("source-b", 0, 4, 3, 1)
        target = make_block("target", 0, 2, 3, 1)
        report = audit_transportability(dataset([source_a, source_b], target))
        self.assertEqual(
            report["effect_transportability_status"],
            "inconclusive_due_to_source_heterogeneity",
        )
        self.assertAlmostEqual(report["source_effect_spread"]["luma"], 3.0)

    def test_rejects_single_source_environment(self):
        with self.assertRaises(TransportabilityAuditError):
            audit_transportability(dataset([make_block("source", 0, 2, 3, 1)], make_block("target", 0, 2, 3, 1)))

    def test_target_diagnostic_is_explicitly_separate_from_pooled_fit(self):
        report = audit_transportability(dataset(
            [make_block("source-a", 0, 2, 3, 1), make_block("source-b", 0, 2, 3, 1)],
            make_block("target", 0, 5, 3, 1),
        ))
        self.assertIn("target_effects_diagnostic_only", report)
        self.assertEqual(report["pooled_source_prediction_rmse"]["signal"], 2.12132034)


if __name__ == "__main__":
    unittest.main()
