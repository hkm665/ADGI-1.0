import random
import unittest

from scripts.causal_grounding_transportability_uncertainty import (
    TransportabilityUncertaintyError,
    audit_replicated_transportability,
)


def make_environment(prefix, blocks, seed, baseline, a, b, interaction, noise=0.03):
    rng = random.Random(seed)
    rows = []
    for block_index in range(blocks):
        block = f"{prefix}-{block_index:02d}"
        for has_a, has_b in ((0, 0), (1, 0), (0, 1), (1, 1)):
            utterance = " ".join(
                token for token, enabled in (("luma", has_a), ("nori", has_b)) if enabled
            )
            delta = (
                baseline + a * has_a + b * has_b
                + interaction * has_a * has_b + rng.gauss(0.0, noise)
            )
            rows.append({
                "id": f"{block}-{has_a}{has_b}",
                "block": block,
                "utterance": utterance,
                "before": {"signal": 0.0},
                "after": {"signal": delta},
                "randomized": True,
            })
    return rows


def make_dataset(target_a=2.0, target_baseline=0.0, source_blocks=12, target_blocks=12):
    return {
        "assignment_protocol": "declared_randomized_factorial",
        "max_interaction_order": 2,
        "training": make_environment("source", source_blocks, 1729, 0.0, 2.0, 3.0, 1.0),
        "holdout": make_environment("target", target_blocks, 2718, target_baseline, target_a, 3.0, 1.0),
    }


class ReplicatedTransportabilityUncertaintyTests(unittest.TestCase):
    def test_stable_effects_are_equivalent_within_predeclared_margin(self):
        report = audit_replicated_transportability(make_dataset(), equivalence_margin=0.2)
        self.assertEqual(report["effect_transportability_status"], "effects_equivalent_within_margin")
        for term in ("luma", "nori", "luma × nori"):
            item = report["effect_terms"][term]
            self.assertEqual(item["status"], "equivalent_within_margin")
            self.assertLessEqual(item["ci_low"], 0.0)
            self.assertGreaterEqual(item["ci_high"], 0.0)

    def test_target_effect_shift_requires_interval_beyond_margin(self):
        report = audit_replicated_transportability(make_dataset(target_a=2.8), equivalence_margin=0.2)
        self.assertEqual(report["effect_transportability_status"], "target_effect_shift_detected")
        item = report["effect_terms"]["luma"]
        self.assertGreater(item["ci_low"], 0.2)
        self.assertEqual(item["status"], "effect_shift_detected")

    def test_baseline_shift_is_separate_from_non_intercept_effects(self):
        report = audit_replicated_transportability(
            make_dataset(target_baseline=3.0), equivalence_margin=0.2
        )
        self.assertEqual(report["effect_transportability_status"], "effects_equivalent_within_margin")
        self.assertGreater(report["baseline_shift_diagnostic"]["ci_low"], 2.0)
        self.assertFalse(report["pooled_prediction_uses_target_for_fit"])

    def test_rejects_too_few_independent_environment_blocks(self):
        with self.assertRaises(TransportabilityUncertaintyError):
            audit_replicated_transportability(make_dataset(source_blocks=2, target_blocks=12))

    def test_rejects_non_positive_equivalence_margin(self):
        with self.assertRaises(TransportabilityUncertaintyError):
            audit_replicated_transportability(make_dataset(), equivalence_margin=0.0)


if __name__ == "__main__":
    unittest.main()
