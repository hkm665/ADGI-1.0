"""alpha.71 tests: conditional fill statistics, entropy gating, pruning, slot identity.

Each test pins one claim that the release report makes. If a claim is not
measurable here, it does not belong in the report.
"""
import copy
import json
import random
import unittest
from pathlib import Path

from adgi.abstract_patterns import (
    _distribution_entropy,
    _slot_candidates,
    induce_abstract_patterns,
    _compute_fingerprint,
    reconstruct_masked,
    unify_slots,
)
from adgi.component_patterns import induce_component_patterns

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples" / "structural_discovery"


def _load(name):
    return json.loads((EXAMPLES / name).read_text())


class TestConditionalStatistics(unittest.TestCase):
    def test_conditional_resolves_a_determined_position(self):
        data = _load("alpha70_correlation.json")
        model = induce_abstract_patterns(data, min_support=2, max_slots=4, min_fixed=2, max_window=10)
        marginal = reconstruct_masked(data, model, training_rows=False, only_positions={2}, use_context=False)
        conditional = reconstruct_masked(data, model, training_rows=False, only_positions={2}, use_context=True)
        self.assertLess(marginal["top1_accuracy"], 0.8)
        self.assertEqual(conditional["top1_accuracy"], 1.0)

    def test_reconstruction_reports_both_baselines(self):
        data = _load("alpha70_correlation.json")
        model = induce_abstract_patterns(data, min_support=2, max_slots=4, min_fixed=2, max_window=10)
        result = reconstruct_masked(data, model, training_rows=False)
        for key in ("marginal_top1_accuracy", "conditional_top1_accuracy", "context_used",
                    "top1_accuracy", "unigram_top1_accuracy"):
            self.assertIn(key, result)

    def test_context_counts_are_induce_time_only(self):
        data = _load("alpha70_correlation.json")
        model = induce_abstract_patterns(data, min_support=2, max_slots=4, min_fixed=2, max_window=10)
        pattern = model["patterns"][0]
        self.assertTrue(pattern.get("slot_context_counts"))
        key = next(iter(pattern["slot_context_counts"]))
        self.assertTrue(all("|" in k or "=" in k for k in pattern["slot_context_counts"][key]))


class TestEntropyGate(unittest.TestCase):
    def test_entropy_is_zero_for_a_point_mass(self):
        self.assertAlmostEqual(_distribution_entropy({"a": 5}), 0.0)

    def test_entropy_is_one_bit_for_a_coin_flip(self):
        self.assertAlmostEqual(_distribution_entropy({"a": 1, "b": 1}), 1.0)

    def test_fuzzier_context_is_refused(self):
        """A conditional table that is flatter than the marginal must be ignored."""
        model = {
            "patterns": [{
                "width": 3,
                "pattern": [
                    {"kind": "literal", "value": "H"},
                    {"kind": "slot", "index": 1},
                    {"kind": "literal", "value": "T"},
                ],
                "slot_fill_counts": {"1": {"x": 90, "y": 10}},
                "slot_context_counts": {"1": {"S9=zz": {"x": 1, "y": 1}}},
            }],
        }
        tokens = ["H", "x", "T"]
        marginal = _slot_candidates(tokens, 1, model, use_context=False)
        conditional = _slot_candidates(tokens, 1, model, use_context=True)
        self.assertGreater(conditional["x"] / conditional["y"], 8.0)
        self.assertAlmostEqual(conditional["x"] / conditional["y"],
                               marginal["x"] / marginal["y"], places=6)


class TestPatternPruning(unittest.TestCase):
    def test_scale_benchmark_yields_one_pattern_per_template(self):
        data = _load("alpha71_agreement_scale.json")
        model = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2, max_window=9)
        self.assertEqual(len(model["patterns"]), 2)

    def test_no_pattern_fixes_a_subject_as_an_anchor(self):
        data = _load("alpha71_agreement_scale.json")
        model = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2, max_window=9)
        subjects = {r["tokens"][1] for r in data["training"]} | {r["tokens"][1] for r in data["holdout"]}
        for pattern in model["patterns"]:
            literals = {item.get("value") for item in pattern["pattern"] if item["kind"] == "literal"}
            self.assertFalse(literals & subjects, "subject memorised as a literal anchor")

    def test_earlier_benchmarks_are_unchanged(self):
        expectations = {
            "alpha68_variable_slots.json": (1, 1.0),
            "alpha69_composed_slots.json": (1, 1.0),
            "alpha70_three_variable.json": (1, 1.0),
            "alpha70_correlation.json": (1, 1.0),
        }
        from adgi.abstract_patterns import evaluate_abstract_patterns
        for name, (n, exact) in expectations.items():
            data = _load(name)
            model = induce_abstract_patterns(data, min_support=2, max_slots=3, min_fixed=2, max_window=10)
            self.assertEqual(len(model["patterns"]), n, name)
            self.assertAlmostEqual(evaluate_abstract_patterns(data, model)["exact_match"], exact, places=3, msg=name)


class TestDeterminismAtScale(unittest.TestCase):
    def test_row_order_does_not_change_the_fingerprint(self):
        data = _load("alpha71_agreement_scale.json")
        base = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2, max_window=9)
        fingerprints = {_compute_fingerprint(base)}
        rng = random.Random(7)
        for _ in range(6):
            shuffled = copy.deepcopy(data)
            rng.shuffle(shuffled["training"])
            model = induce_abstract_patterns(shuffled, min_support=5, max_slots=4, min_fixed=2, max_window=9)
            fingerprints.add(_compute_fingerprint(model))
        self.assertEqual(len(fingerprints), 1)


class TestSlotIdentity(unittest.TestCase):
    def test_unify_reports_per_pair_evidence(self):
        data = _load("alpha70_three_variable.json")
        model = induce_abstract_patterns(data, min_support=2, max_slots=3, min_fixed=2, max_window=10)
        result = unify_slots(model)
        self.assertIn("evidence", result)
        self.assertEqual(result["pairs_total"], len(result["evidence"]))
        for entry in result["evidence"]:
            self.assertIn(entry["decision"],
                          {"merged", "rejected_low_overlap", "rejected_no_shared_anchor"})

    def test_shared_anchor_requirement_blocks_cross_pattern_merges(self):
        data = _load("alpha71_agreement_scale.json")
        model = induce_abstract_patterns(data, min_support=5, max_slots=4, min_fixed=2, max_window=9)
        strict = unify_slots(model, threshold=0.5, require_shared_anchor=True)
        loose = unify_slots(model, threshold=0.5, require_shared_anchor=False)
        # Without the anchor requirement identical fill distributions merge across
        # templates; with it they stay distinct because they are anchored differently.
        self.assertLess(loose["canonical_slots"], strict["canonical_slots"])
        self.assertEqual(strict["canonical_slots"], 6)
        self.assertGreater(strict["pairs_rejected"], 0)

    def test_component_patterns_record_slot_entropy(self):
        data = _load("alpha70_component_slots.json")
        model = induce_component_patterns(data, max_slot_width=3)
        patterns = model["patterns"] if isinstance(model, dict) else model
        self.assertTrue(patterns)
        for pattern in patterns:
            self.assertIn("mean_slot_entropy", pattern)
            self.assertGreaterEqual(pattern["mean_slot_entropy"], 0.0)


if __name__ == "__main__":
    unittest.main()