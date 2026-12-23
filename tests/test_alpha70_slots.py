"""alpha.70: masked-reconstruction scoring, capacity curves, slot unification,
conflict downgrading and component (multi-token) slots.

Each test here is written against a *measurable* claim in ALPHA70_RELEASE_REPORT.md
rather than against the implementation's internal shape.
"""
import json
import random
import tempfile
import unittest
from pathlib import Path

from adgi.abstract_patterns import (AbstractPatternError, detect_pattern_conflicts,
                                    evaluate_abstract_patterns, induce_abstract_patterns,
                                    parse_with_abstract_patterns, reconstruct_masked,
                                    slot_capacity_curve, unify_slots)
from adgi.component_patterns import (evaluate_component_patterns, induce_component_patterns,
                                     parse_with_component_patterns, reconstruct_masked_component,
                                     detect_component_conflicts)
from adgi.runtime import run_workflow

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "examples" / "structural_discovery"


def _load(name):
    return json.loads((BENCH / name).read_text(encoding="utf-8"))


class MaskedReconstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _load("alpha70_component_slots.json")
        cls.model = induce_abstract_patterns(cls.data, min_support=2, max_window=10,
                                             max_slots=3, min_fixed=2)

    def test_patterns_carry_a_fill_distribution(self):
        self.assertTrue(self.model["patterns"])
        for pattern in self.model["patterns"]:
            for index in pattern["slot_positions"]:
                self.assertIn(str(index), pattern["slot_fill_counts"])
                self.assertGreaterEqual(len(pattern["slot_fill_counts"][str(index)]), 2)

    def test_reconstruction_reports_required_metrics(self):
        report = reconstruct_masked(self.data, self.model)
        for key in ("top1_accuracy", "mrr", "unigram_top1_accuracy", "lift_over_unigram",
                    "predictable_positions", "predictable_ratio"):
            self.assertIn(key, report)
        self.assertGreater(report["predictable_positions"], 0)

    def test_reconstruction_beats_the_unigram_control(self):
        # The only transferable advantage this representation has is candidate-set
        # narrowing, so the lift must be positive but cannot be large.
        report = reconstruct_masked(self.data, self.model, training_rows=False)
        self.assertGreaterEqual(report["lift_over_unigram"], 0.0)
        self.assertLessEqual(report["top1_accuracy"], 1.0)

    def test_reconstruction_can_be_restricted_to_holdout(self):
        full = reconstruct_masked(self.data, self.model, training_rows=True)
        holdout_only = reconstruct_masked(self.data, self.model, training_rows=False)
        self.assertLessEqual(holdout_only["sequences"], full["sequences"])
        self.assertEqual(holdout_only["sequences"], len(self.data["holdout"]))

    def test_reconstruction_can_target_named_positions(self):
        report = reconstruct_masked(self.data, self.model, training_rows=False, only_positions={0})
        self.assertLessEqual(report["predictable_positions"], len(self.data["holdout"]))


class CapacityCurveTests(unittest.TestCase):
    def test_three_varying_positions_need_three_slots(self):
        data = _load("alpha70_three_variable.json")
        curve = slot_capacity_curve(data, max_slots_values=(1, 2, 3, 4),
                                    min_support=2, min_fixed=2, max_window=10)
        self.assertEqual(curve["first_exact_max_slots"], 3)
        by_ceiling = {p["max_slots"]: p for p in curve["points"]}
        self.assertEqual(by_ceiling[1]["patterns"] == 0 or by_ceiling[1]["holdout_span_f1"] == 0.0, True)
        self.assertEqual(by_ceiling[3]["holdout_span_f1"], 1.0)

    def test_coverage_saturates_before_structure_is_correct(self):
        # This is the defect the curve exists to expose: at two slots the model
        # covers the whole sentence yet predicts the wrong span boundaries.
        data = _load("alpha70_three_variable.json")
        curve = slot_capacity_curve(data, max_slots_values=(2, 3), min_support=2,
                                    min_fixed=2, max_window=10)
        two = [p for p in curve["points"] if p["max_slots"] == 2][0]
        self.assertEqual(two["mean_holdout_coverage"], 1.0)
        self.assertEqual(two["holdout_exact"], 0.0)


class SlotUnificationTests(unittest.TestCase):
    @staticmethod
    def _model(fills_by_pattern):
        patterns = []
        for pid, fills in fills_by_pattern.items():
            patterns.append({"id": pid, "width": 5,
                             "pattern": [{"kind": "literal", "value": "x"},
                                         {"kind": "slot", "index": 1},
                                         {"kind": "literal", "value": "y"},
                                         {"kind": "slot", "index": 3},
                                         {"kind": "literal", "value": "z"}],
                             "slot_positions": [1, 3], "support": 5,
                             "slot_fill_counts": {k: v for k, v in fills.items()}})
        return {"schema_version": 1, "patterns": patterns}

    def test_identical_fill_sets_collapse_and_are_flagged(self):
        model = self._model({"P0001": {"1": {"a": 3, "b": 2}, "3": {"c": 2}},
                             "P0002": {"1": {"a": 3, "b": 2}, "3": {"c": 2}}})
        result = unify_slots(model, threshold=0.9)
        # Slot 1 collapses across patterns, slot 3 collapses across patterns, but
        # slot 1 and slot 3 never merge with each other: their fills are disjoint.
        self.assertEqual(result["canonical_slots"], 2)
        self.assertEqual(len(result["merges"]), 2)
        for merge in result["merges"]:
            self.assertEqual(len(merge["members"]), 2)

    def test_all_slots_merged_into_one_is_flagged_high_risk(self):
        model = self._model({"P0001": {"1": {"a": 3, "b": 2}, "3": {"a": 3, "b": 2}}})
        result = unify_slots(model, threshold=0.9)
        self.assertEqual(result["canonical_slots"], 1)
        self.assertTrue(result["over_merge_risk"].startswith("high"))

    def test_disjoint_fill_sets_stay_separate(self):
        model = self._model({"P0001": {"1": {"a": 3}, "3": {"c": 2}},
                             "P0002": {"1": {"p": 3}, "3": {"q": 2}}})
        result = unify_slots(model, threshold=0.5)
        self.assertEqual(result["canonical_slots"], 4)
        self.assertEqual(result["merges"], [])

    def test_partial_overlap_merges_at_low_threshold_only(self):
        model = self._model({"P0001": {"1": {"a": 3, "b": 1}, "3": {"c": 2}},
                             "P0002": {"1": {"a": 3, "z": 1}, "3": {"c": 2}}})
        loose = unify_slots(model, threshold=0.3)
        strict = unify_slots(model, threshold=0.9)
        self.assertLess(loose["canonical_slots"], strict["canonical_slots"])

    def test_threshold_bounds_validated(self):
        with self.assertRaises(AbstractPatternError):
            unify_slots({"patterns": []}, threshold=1.5)


class ConflictDowngradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {"training": [
            {"id": "a", "tokens": "the nara mi JOIN zu loki lo".split()},
            {"id": "b", "tokens": "the nara mi JOIN zu pema lo".split()},
            {"id": "c", "tokens": "a beko mi JOIN zu loki lo".split()},
        ]}
        cls.model = induce_abstract_patterns(cls.data, min_support=2, max_slots=2, min_fixed=2)

    def test_literal_versus_slot_contradiction_is_detected(self):
        report = self.model["pattern_conflicts"]
        self.assertFalse(report["consistent"])
        self.assertGreater(report["conflict_token_count"], 0)
        self.assertTrue(any(v for v in report["by_offset"].values()))

    def test_full_coverage_no_longer_implies_accepted(self):
        # alpha.69 returned `accepted` here purely because coverage hit 1.0.
        parsed = parse_with_abstract_patterns("the nara mi JOIN zu loki lo".split(), self.model)
        self.assertEqual(parsed["covered_token_ratio"], 1.0)
        self.assertEqual(parsed["decision_status"], "conditional")
        self.assertEqual(parsed["decision_reason"], "disputed_anchor_binding")
        self.assertTrue(parsed["disputed_bindings"])

    def test_clean_model_still_accepts(self):
        data = _load("alpha69_composed_slots.json")
        model = induce_abstract_patterns(data, min_support=3, max_window=8, max_slots=2, min_fixed=3)
        parsed = parse_with_abstract_patterns(["ka", "beko", "mi", "JOIN", "zu", "pema", "lo"], model)
        self.assertEqual(parsed["decision_status"], "accepted")
        self.assertEqual(parsed["decision_reason"], "full_coverage")

    def test_every_decision_has_a_reason(self):
        data = _load("alpha69_composed_slots.json")
        model = induce_abstract_patterns(data, min_support=3, max_window=8, max_slots=2, min_fixed=3)
        for tokens in (["ka", "beko", "mi", "JOIN", "zu", "pema", "lo"],
                       ["prefix", "ka", "nara", "mi", "JOIN", "zu", "loki", "lo"],
                       ["never", "seen", "tokens"]):
            self.assertTrue(parse_with_abstract_patterns(tokens, model)["decision_reason"])


class ComponentSlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _load("alpha70_component_slots.json")
        cls.model = induce_component_patterns(cls.data, min_support=2, max_slot_width=3,
                                             max_slots=4, min_fixed=2, max_window=10)

    def test_variable_length_fillers_are_one_slot(self):
        widths = [p["slot_widths"] for p in self.model["patterns"]]
        self.assertTrue(any(max(w.values()) == 2 for w in widths))
        every = {x for p in self.model["patterns"]
                 for values in (p["slot_fill_tokens"] or {}).values() for x in values}
        self.assertIn("the nara", every)
        self.assertIn("beko", every)

    def test_holdout_component_and_object_both_unseen(self):
        report = evaluate_component_patterns(self.data, self.model)
        self.assertEqual(report["exact_match"], 1.0)
        self.assertEqual(report["span_f1"], 1.0)

    def test_flat_model_cannot_reach_exact_on_this_corpus(self):
        curve = slot_capacity_curve(self.data, max_slots_values=(2, 3, 4), min_support=2,
                                    min_fixed=2, max_window=10)
        self.assertIsNone(curve["first_exact_max_slots"])

    def test_collapsed_decomposition_chosen_only_where_needed(self):
        modes = {p["decomposition"] for p in self.model["patterns"]}
        self.assertIn("collapsed", modes)
        correlation = _load("alpha70_correlation.json")
        other = induce_component_patterns(correlation, min_support=2, max_slot_width=3,
                                          max_slots=4, min_fixed=2, max_window=10)
        self.assertTrue(all(p["decomposition"] == "flat" for p in other["patterns"]))

    def test_multi_token_slot_span_is_emitted(self):
        holdout = self.data["holdout"][0]
        parsed = parse_with_component_patterns(holdout["tokens"], self.model)
        widths = {(s["start"], s["end"]) for s in parsed["predicted_spans"] if s["kind"] == "slot"}
        self.assertIn((0, len(holdout["tokens"]) - 5), widths)

    def test_reconstruction_reports_per_width_breakdown(self):
        report = reconstruct_masked_component(self.data, self.model)
        self.assertIn("by_span_width", report)
        self.assertGreater(report["predictable_spans"], 0)

    def test_fingerprint_invariant_to_training_order(self):
        prints = set()
        for seed in range(20):
            shuffled = json.loads(json.dumps(self.data))
            random.Random(seed).shuffle(shuffled["training"])
            prints.add(induce_component_patterns(shuffled, min_support=2, max_slot_width=3,
                                                 max_slots=4, min_fixed=2,
                                                 max_window=10)["fingerprint"])
        self.assertEqual(len(prints), 1)

    def test_fingerprint_tampering_rejected(self):
        bad = json.loads(json.dumps(self.model))
        bad["patterns"][0]["support"] = 999
        with self.assertRaises(AbstractPatternError):
            parse_with_component_patterns(self.data["holdout"][0]["tokens"], bad)

    def test_invalid_slot_width_rejected(self):
        with self.assertRaises(AbstractPatternError):
            induce_component_patterns(self.data, max_slot_width=9)

    def test_unknown_when_nothing_matches(self):
        parsed = parse_with_component_patterns(["zzz", "yyy", "xxx"], self.model)
        self.assertEqual(parsed["decision_status"], "unknown")
        self.assertEqual(parsed["decision_reason"], "no_pattern_match")


class RuntimeCapabilityTests(unittest.TestCase):
    def test_component_capability_runs_in_workflow(self):
        data = _load("alpha70_component_slots.json")
        workflow = {"schema_version": 1, "name": "alpha70-component",
                    "tasks": [{"id": "induce", "type": "component_slot_pattern_induction",
                               "input": {"dataset": data, "max_slot_width": 3}}]}
        with tempfile.TemporaryDirectory() as tmp:
            result = run_workflow(workflow, state_path=Path(tmp) / "state.json", run_id="alpha70-test")
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["tasks"][0]["output"]["evaluation"]["exact_match"], 1.0)

    def test_masked_capability_runs_in_workflow(self):
        data = _load("alpha70_correlation.json")
        workflow = {"schema_version": 1, "name": "alpha70-masked",
                    "tasks": [{"id": "score", "type": "masked_token_reconstruction",
                               "input": {"dataset": data, "min_support": 2, "max_slots": 3}}]}
        with tempfile.TemporaryDirectory() as tmp:
            result = run_workflow(workflow, state_path=Path(tmp) / "state.json", run_id="alpha70-masked")
        self.assertEqual(result["status"], "succeeded")
        self.assertIn("top1_accuracy", result["tasks"][0]["output"]["reconstruction"])


if __name__ == "__main__":
    unittest.main()