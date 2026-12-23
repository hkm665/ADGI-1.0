"""Tests for ACS 0.4: the runtime trace, the two-process environment, and the rule that a
complementary pair must not be reported as two working scorers."""
from __future__ import annotations

import unittest

from adgi.acs import machine, trace, twoprocess as two


class TraceTests(unittest.TestCase):
    def test_the_trace_records_field_access(self):
        state = trace.TracedState()
        pool = two.corpus(8, 3)
        for row in pool[:2]:
            state.add(row)
        fields = trace.fields_read(
            __import__("adgi.acs.signals", fromlist=["SCORERS"]).SCORERS["M_compression"],
            state, pool)
        self.assertIn("weights", fields)
        self.assertNotIn("observed", fields)

    def test_compression_does_not_read_the_rows(self):
        report = trace.audit(seeds=(11, 23))
        self.assertFalse(report["m_reads_raw_data"])
        self.assertTrue(report["m_reads_posterior"])

    def test_identical_statistic_gives_identical_scores(self):
        report = trace.audit(seeds=(11,))
        self.assertTrue(report["sufficient_statistic_equal_on_test_pair"])
        self.assertTrue(all(report["identical_under_same_sufficient_statistic"].values()))

    def test_the_fixed_ratio_is_not_universal(self):
        report = trace.audit(seeds=(11, 23, 37))
        spread = report["projection_of_M_on_I"]["max"] - report["projection_of_M_on_I"]["min"]
        self.assertGreater(spread, 0.01)

    def test_verdict_names_the_shared_statistic(self):
        report = trace.audit(seeds=(11,))
        self.assertIn("violation-count", report["verdict"])


class RepresentationTests(unittest.TestCase):
    def test_split_adds_units_and_hypotheses(self):
        base = two.hypothesis_space(two.BASE_UNITS)
        refined = two.hypothesis_space(two.split_unit(two.BASE_UNITS, two.PARITY_CELL))
        self.assertEqual(len(base), 16)
        self.assertEqual(len(refined), 32)

    def test_refined_space_contains_the_coarse_predictions(self):
        # every coarse table must survive as a constant extension, otherwise a split could win
        # by forbidding the right answer
        base = two.hypothesis_space(two.BASE_UNITS)
        refined = two.hypothesis_space(two.split_unit(two.BASE_UNITS, two.PARITY_CELL))
        coarse_projections = {(t[((0, 0), None)], t[((0, 1), None)], t[((1, 0), None)],
                               t[((1, 1), None)]) for t in base}
        refined_projections = {(t[((0, 0), None)], t[((0, 1), None)], t[((1, 0), None)],
                                t[((1, 1), 0)]) for t in refined}
        self.assertEqual(coarse_projections, refined_projections)

    def test_split_pays_only_with_a_counterexample(self):
        payoff = two.split_payoff_probe()
        self.assertEqual(payoff["0"]["gain"], 0.0)
        self.assertGreater(payoff["2"]["gain"], 0.0)


class ProcessTests(unittest.TestCase):
    def test_structure_action_ignores_the_posterior(self):
        rep = two.Rep(two.BASE_UNITS, two.stratified_seed(5))
        self.assertIsNone(two.structure_action(rep))       # no rows in the special cell
        mixed = list(rep.observed)
        mixed.append({"frame": 1, "subject": 1, "object": 0, "y": 1})
        mixed.append({"frame": 1, "subject": 1, "object": 1, "y": 0})
        rep2 = two.Rep(two.BASE_UNITS, mixed)
        self.assertIsNotNone(two.structure_action(rep2))

    def test_discrimination_picks_the_unobserved_cell(self):
        rep = two.Rep(two.BASE_UNITS, two.stratified_seed(5))
        pool = two.corpus(32, 5 * 23 + 7)
        idx = two.discrimination_action(rep, pool, list(range(len(pool))))
        self.assertEqual((pool[idx]["frame"], pool[idx]["subject"]), two.PARITY_CELL)

    def test_evidence_alone_cannot_pass_the_ceiling(self):
        c = two.run_arm("C", seed=11)
        a = two.run_arm("A", seed=11)
        self.assertAlmostEqual(c["utility"], a["utility"], places=6)

    def test_structure_alone_cannot_start_without_a_counterexample(self):
        b = two.run_arm("B", seed=11)
        self.assertEqual(b["spent"]["structure"], 0)

    def test_the_pair_beats_either_half(self):
        cross = two.factorial(seeds=(11, 23, 37))
        self.assertEqual(cross["delta_M"], 0.0)
        self.assertEqual(cross["delta_I"], 0.0)
        self.assertGreater(cross["interaction_gamma"], 0.0)


class ArchitectureTests(unittest.TestCase):
    def test_decision_follows_the_numbers(self):
        report = {"delta_M": 0.0, "delta_I": 0.0, "interaction_gamma": 0.09}
        self.assertEqual(two.architecture_decision(report)["verdict"],
                         "two_processes_one_scorer_disputed")
        report = {"delta_M": 0.2, "delta_I": 0.2, "interaction_gamma": 0.2}
        self.assertEqual(two.architecture_decision(report)["verdict"],
                         "two_independent_processes")
        report = {"delta_M": 0.0, "delta_I": 0.0, "interaction_gamma": 0.0}
        self.assertEqual(two.architecture_decision(report)["verdict"], "merge")

    def test_separation_failure_has_its_own_state(self):
        result = machine.decide(gate_passed=True, router_passed=True, mechanism_passed=True,
                                cost_passed=None, replication_passed=None,
                                separation_passed=False, separation={"gamma": 0.0})
        self.assertEqual(result["state"], "PROCESS_SEPARATION_FAILED")
        self.assertTrue(result["later_stages_may_not_be_cited"])


if __name__ == "__main__":
    unittest.main()