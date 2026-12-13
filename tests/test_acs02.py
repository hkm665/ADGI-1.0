"""Tests for the ACS 0.2 protocol: the gates must be able to stop the experiment."""
from __future__ import annotations

import dataclasses
import unittest

from adgi.acs import budget, counterfactuals, environment, gaps, h_gate, protocol, runner, signals


class PreregistrationTests(unittest.TestCase):
    def test_delta_must_be_a_fraction(self):
        with self.assertRaises(protocol.ProtocolError):
            protocol.Preregistration(experiment="x", delta=0.0, delta_rationale="")
        with self.assertRaises(protocol.ProtocolError):
            protocol.Preregistration(experiment="x", delta=1.5, delta_rationale="")

    def test_three_seeds_are_the_minimum(self):
        with self.assertRaises(protocol.ProtocolError):
            protocol.Preregistration(experiment="x", delta=0.02, delta_rationale="", seeds=(1, 2))

    def test_judge_separates_pass_weak_and_fail(self):
        registration = protocol.Preregistration(experiment="x", delta=0.02, delta_rationale="")
        passed = protocol.judge("a", [0.30, 0.31, 0.29, 0.30], registration)
        weak = protocol.judge("b", [0.004, 0.006, 0.005, 0.004], registration)
        failed = protocol.judge("c", [-0.10, 0.01, -0.05, 0.02], registration)
        self.assertEqual(passed.status, "passed")
        self.assertEqual(weak.status, "weak")
        self.assertEqual(failed.status, "failed")

    def test_require_blocks_a_dependent_experiment(self):
        gate = protocol.Verdict("h_gate", "failed", 0.02, reason="no transfer")
        with self.assertRaises(protocol.GateBlocked):
            protocol.require(gate, dependent="selection orders")

    def test_holm_rejects_when_no_comparison_survives(self):
        out = protocol.holm({"a": 0.09, "b": 0.09, "c": 0.09}, alpha=0.05)
        self.assertFalse(any(item["significant"] for item in out.values()))

    def test_power_analysis_flags_an_underpowered_design(self):
        out = protocol.power_analysis(0.28, 0.02, observed_n=7)
        self.assertEqual(out["verdict"], "underpowered")
        self.assertGreater(out["required_n"], 1000)


class EnvironmentTests(unittest.TestCase):
    def test_pool_has_the_scarce_cell_but_only_just(self):
        pool = environment.make_pool(123)
        rare = [r for r in pool if (r["frame"], r["subject"]) == (1, 1)]
        self.assertEqual(len(rare), 2)
        self.assertEqual(len(pool), sum(environment.POOL_CELL_COUNTS.values()))

    def test_hypothesis_space_is_the_whole_cell_table_space(self):
        self.assertEqual(len(environment.HYPOTHESES), 16)
        for name, rule in environment.HYPOTHESES.items():
            self.assertIn(rule({"frame": 0, "subject": 0, "object": 0}), (0, 1), name)

    def test_map_is_deterministic_between_identical_runs(self):
        registration = runner.default_registration()
        first = environment.Experiment(registration, 11).run(signals.STRATEGIES["I_information"])
        second = environment.Experiment(registration, 11).run(signals.STRATEGIES["I_information"])
        self.assertEqual(first["accuracy"], second["accuracy"])
        self.assertEqual(first["cells_asked"], second["cells_asked"])


class SignalTests(unittest.TestCase):
    def test_signals_abstain_when_nothing_separates_the_survivors(self):
        rows, check, extras = counterfactuals.disagreement_removal_v2(seed=17)
        registration = runner.default_registration()
        for name in signals.SIGNALS:
            result = environment.Experiment(registration, 11, rows=rows,
                                            pre_observations=extras["pre_observations"]
                                            ).run(signals.STRATEGIES[name])
            self.assertEqual(result["queries"], 0, name)

    def test_random_order_stays_inside_the_pool(self):
        state = environment.State()
        pool = environment.make_pool(5)
        index = signals.STRATEGIES["R_random"](state, pool, {"scoring_ops": 0, "queries": 0})
        self.assertIsNotNone(index)
        self.assertTrue(0 <= index < len(pool))


class CounterfactualTests(unittest.TestCase):
    def test_target_decoupling_keeps_both_marginals_and_kills_the_relation(self):
        rows, check, _ = counterfactuals.target_decoupling(seed=17)
        self.assertTrue(check["valid"])
        self.assertLess(check["mi_after"], 0.02)
        self.assertTrue(check["label_marginal_preserved"])
        self.assertTrue(check["cell_marginal_preserved"])

    def test_structure_randomisation_preserves_the_positive_rate(self):
        rows, check, _ = counterfactuals.structure_randomisation(seed=17)
        self.assertTrue(check["valid"])
        self.assertGreater(check["h_y_given_cell_after"], 0.9)
        self.assertTrue(check["positive_rate_preserved"])

    def test_disagreement_removal_concentrates_the_posterior(self):
        rows, check, extras = counterfactuals.disagreement_removal_v2(seed=17)
        self.assertTrue(check["valid"])
        self.assertEqual(len(check["survivors"]), 1)
        self.assertGreaterEqual(check["map_mass"], 0.99)
        self.assertTrue(extras["pre_observations"])

    def test_every_manipulation_reports_a_check(self):
        for name, manipulation in counterfactuals.MANIPULATIONS.items():
            produced = manipulation(seed=17)
            self.assertGreaterEqual(len(produced), 2, name)
            self.assertIn("valid", produced[1], name)


class RouterTests(unittest.TestCase):
    def test_router_matches_every_constructed_gap(self):
        report = gaps.validate_router()
        self.assertEqual(report["exact_match_rate"], 1.0)
        self.assertTrue(report["unknown_gap_not_forced"])

    def test_unseen_cells_are_not_double_counted_as_disagreement(self):
        base = environment.make_corpus(200, seed=404)
        state = environment.State()
        for row in [r for r in base if (r["frame"], r["subject"]) == (0, 0)][:4]:
            state.add(row)
        vector = gaps.gap_vector(state, base)
        self.assertGreater(vector.coverage, 0.5)
        self.assertEqual(vector.disagreement, 0.0)

    def test_route_is_multi_label_and_can_refuse_to_route(self):
        route = gaps.route(gaps.GapVector(1.0, 0.0, 3.0))
        self.assertIn("M_compression", route.signals)
        self.assertIn("E_error", route.signals)
        stop = gaps.route(gaps.GapVector(0.0, 0.0, 0.0))
        self.assertTrue(stop.stop)
        self.assertEqual(stop.signals, [])


class HGateTests(unittest.TestCase):
    def test_literal_keys_fail_the_gate_and_layout_keys_pass(self):
        literal = h_gate.run_gate(mode="literal")
        layout = h_gate.run_gate(mode="layout")
        self.assertEqual(literal["status"], "failed")
        self.assertEqual(literal["metrics"]["recognition_rate"], 0.0)
        self.assertEqual(layout["status"], "passed")
        self.assertEqual(layout["metrics"]["recognition_rate"], 1.0)

    def test_nothing_migrates_where_nothing_is_asserted(self):
        literal = h_gate.run_gate(mode="literal")
        self.assertEqual(literal["metrics"]["rows_covered"], 0)
        self.assertEqual(literal["metrics"]["error_migration_rate"], 0.0)


class BudgetTests(unittest.TestCase):
    def test_cost_matched_budgets_are_capped_and_ordered(self):
        ledgers = {"cheap": budget.CostLedger("cheap", scoring_ops=8, actions=8),
                   "dear": budget.CostLedger("dear", scoring_ops=12000, actions=8)}
        matched = budget.cost_matched_budgets(ledgers, cap_actions=32)
        self.assertEqual(matched["dear"], 8)
        self.assertGreater(matched["cheap"], matched["dear"])
        self.assertLessEqual(matched["cheap"], 32)

    def test_price_sensitivity_reports_a_winner_at_every_price(self):
        table = budget.sensitivity_table({"a": 0.4, "b": 0.2}, {"a": 12000.0, "b": 8.0}, 8)
        self.assertEqual(len(table), len(budget.PRICE_SENSITIVITY))
        for row in table:
            self.assertIn(row["best"], ("a", "b"))


class RunnerTests(unittest.TestCase):
    def test_overall_label_is_never_stronger_than_its_weakest_requirement(self):
        registration = dataclasses.replace(runner.default_registration(), seeds=(11, 23, 37))
        report = runner.run(registration)
        self.assertIn(report["overall"],
                      ("blocked", "failed", "failed_router", "inconclusive_specificity",
                       "passed_limited_scope"))
        requirements = report["overall_requirements"]
        if report["overall"] == "passed_limited_scope":
            self.assertTrue(all(requirements[key] for key in
                                ("L0_h_gate", "L1_router_exact_match", "L2_any_signal_passed",
                                 "L4_specificity", "L5_transfer", "L6_dual_budget")))

    def test_a_failed_gate_blocks_the_selection_experiment(self):
        original = runner.run_gate
        runner.run_gate = lambda mode="literal": {"mode": mode, "metrics": {}, "status": "failed"}
        try:
            report = runner.run(dataclasses.replace(runner.default_registration(),
                                                    seeds=(11, 23, 37)))
        finally:
            runner.run_gate = original
        self.assertEqual(report["overall"], "blocked")
        self.assertIsNone(report["L2_signals"])
        self.assertIn("blocked_reason", report)

    def test_dual_budget_is_always_reported(self):
        registration = dataclasses.replace(runner.default_registration(), seeds=(11, 23, 37))
        report = runner.run(registration)
        self.assertTrue(report["L6_audit"]["dual_budget_reported"])
        self.assertIn("cost_matched", report["L3_effect"])
        self.assertIn("price_sensitivity", report["L3_effect"])


if __name__ == "__main__":
    unittest.main()