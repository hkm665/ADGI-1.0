"""Tests for ACS 0.3: the audit, the frozen orthogonality design, the design calculator, the
state machine, and the fact that none of them may speak for a stage that did not run."""
from __future__ import annotations

import dataclasses
import unittest

from adgi.acs import audit as audit_mod
from adgi.acs import design, machine, orthogonal, runner
from adgi.acs.environment import State, make_pool


class AuditTests(unittest.TestCase):
    def test_kendall_tau_on_known_orderings(self):
        self.assertEqual(audit_mod.kendall_tau([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertEqual(audit_mod.kendall_tau([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertEqual(audit_mod.kendall_tau([1, 1, 1], [1, 2, 3]), 1.0)

    def test_constant_vectors_are_not_called_affine(self):
        fit = audit_mod.affine_fit([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
        self.assertIsNone(fit["affine"])
        self.assertIn("constant", fit["reason"])

    def test_perfect_affine_relation_is_detected(self):
        fit = audit_mod.affine_fit([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
        self.assertTrue(fit["affine"])
        self.assertAlmostEqual(fit["slope"], 2.0)

    def test_distinct_count_ignores_numerical_noise(self):
        self.assertEqual(audit_mod.distinct_count([1.0, 1.0 + 1e-12, 2.0]), 2)

    def test_audit_reads_the_scorers_the_runner_uses(self):
        report = audit_mod.audit(seeds=(11, 23, 37))
        self.assertEqual(report["states_examined"], 12)
        self.assertEqual(report["scorers_audited"],
                         ["E_error", "I_information", "M_compression"])
        self.assertIn("affine_fraction", report)
        self.assertIn("tie_break_decided_rate", report)

    def test_scores_are_piecewise_constant_over_cells(self):
        pool = make_pool(11 * 31 + 1)
        state = State()
        state.add(pool[0])
        ledger = {"scoring_ops": 0}
        scores = audit_mod.SCORERS["I_information"](state, pool, ledger)
        by_cell: dict = {}
        for row, score in zip(pool, scores):
            key = (row["frame"], row["subject"])
            by_cell.setdefault(key, set()).add(round(score, 12))
        self.assertTrue(all(len(v) == 1 for v in by_cell.values()))
        self.assertLessEqual(len(by_cell), 4)


class OrthogonalTests(unittest.TestCase):
    def test_base_state_has_a_defined_map_and_a_frozen_posterior(self):
        z = orthogonal.base_state()
        self.assertEqual(z.map(), "cell_1001")
        self.assertAlmostEqual(sum(z.weights.values()), 1.0, places=12)

    def test_each_manipulation_moves_its_target_and_nothing_else(self):
        report = orthogonal.run_orth()
        for name, cell in report["cells"].items():
            self.assertTrue(cell["check"][cell["target"]]["responded"], name)
            for signal, eq in cell["equivalence"].items():
                self.assertTrue(eq["equivalent"], f"{name}/{signal}")
                self.assertEqual(eq["ci"], [0.0, 0.0], f"{name}/{signal} must be identical")
        self.assertTrue(report["orthogonality_established"])

    def test_factorial_separates_compression_from_information(self):
        effects = orthogonal.factorial()["main_effects"]
        self.assertGreater(effects["M_compression"]["of_compressibility"], 0.01)
        self.assertAlmostEqual(effects["M_compression"]["of_disagreement"], 0.0, places=6)
        self.assertGreater(effects["I_information"]["of_disagreement"], 0.1)
        self.assertAlmostEqual(effects["I_information"]["of_compressibility"], 0.0, places=6)

    def test_error_signal_ignores_both_factors(self):
        effects = orthogonal.factorial()["main_effects"]["E_error"]
        self.assertAlmostEqual(effects["of_compressibility"], 0.0, places=6)
        self.assertAlmostEqual(effects["of_disagreement"], 0.0, places=6)

    def test_live_replication_reports_what_it_finds(self):
        out = orthogonal.live_replication(seeds=(11, 23, 37))
        self.assertIn("conclusion", out)
        self.assertIn(out["affine_fraction"], (0.0, 1.0, None))

    def test_tost_rejects_a_change_outside_tolerance(self):
        inside = orthogonal.tost([0.0, 0.0, 0.0], 1e-6)
        outside = orthogonal.tost([0.5, 0.6, 0.4], 1e-6)
        self.assertTrue(inside["equivalent"])
        self.assertFalse(outside["equivalent"])


class DesignTests(unittest.TestCase):
    pilot = {"E_error": [0.45, 0.515, 0.44, 0.215, 0.43],
             "M_compression": [0.45, 0.515, 0.44, 0.215, 0.43],
             "I_information": [0.45, 0.515, 0.44, 0.215, 0.43],
             "R_random": [0.45, -0.185, 0.44, 0.43, 0.2]}

    def test_paired_deltas_use_the_baseline_within_seed(self):
        deltas = design.paired_deltas(self.pilot)
        self.assertEqual(set(deltas), {"E_error", "M_compression", "I_information"})
        self.assertAlmostEqual(deltas["E_error"][1], 0.515 - (-0.185))

    def test_holm_power_rises_with_sample_size(self):
        low = design.holm_power(5, 0.13, 0.29, sims=200)
        high = design.holm_power(400, 0.13, 0.29, sims=200)
        self.assertLess(low, high)

    def test_detectable_effect_shrinks_as_n_grows(self):
        small = design.detectable_effect(10, 0.29)
        large = design.detectable_effect(1000, 0.29)
        self.assertGreater(small, large)

    def test_design_report_rejects_an_unreachable_delta(self):
        report = design.design_report(self.pilot, 0.002, feasible_n=20)
        self.assertFalse(report["delta_reachable_at_feasible_n"])
        self.assertIn("not reachable", report["verdict"])

    def test_stopping_rule_refuses_interim_looks_and_optional_continuation(self):
        with self.assertRaises(ValueError):
            design.StoppingRule(10, look_at=5)
        rule = design.StoppingRule(2)
        rule.record()
        rule.record()
        self.assertTrue(rule.should_stop())
        with self.assertRaises(RuntimeError):
            rule.record()


class MachineTests(unittest.TestCase):
    def test_gate_failure_blocks_and_forbids_citing_later_stages(self):
        out = machine.decide(gate_passed=False, router_passed=True, mechanism_passed=True,
                            cost_passed=True, replication_passed=True)
        self.assertEqual(out["state"], "BLOCKED")
        self.assertTrue(out["later_stages_may_not_be_cited"])

    def test_mechanism_failure_is_not_reported_as_missing_gain(self):
        out = machine.decide(gate_passed=True, router_passed=True, mechanism_passed=False,
                            cost_passed=False, replication_passed=False)
        self.assertEqual(out["state"], "MECHANISM_UNRESOLVED")
        self.assertNotEqual(out["state"], "NO_DEMONSTRATED_GAIN")

    def test_identifiable_but_worthless_is_its_own_state(self):
        out = machine.decide(gate_passed=True, router_passed=True, mechanism_passed=True,
                            cost_passed=False, replication_passed=None)
        self.assertEqual(out["state"], "NO_DEMONSTRATED_GAIN")

    def test_missing_replication_is_not_a_pass(self):
        out = machine.decide(gate_passed=True, router_passed=True, mechanism_passed=True,
                            cost_passed=True, replication_passed=None)
        self.assertEqual(out["state"], "NOT_REPLICATED")

    def test_full_pass_stays_inside_its_scope(self):
        out = machine.decide(gate_passed=True, router_passed=True, mechanism_passed=True,
                            cost_passed=True, replication_passed=True)
        self.assertEqual(out["state"], "REPLICATED_CONSTRAINED")
        self.assertIn("general autonomy is not implied", out["reason"])


class Runner03Tests(unittest.TestCase):
    def test_run_reports_a_state_from_the_registered_vocabulary(self):
        report = runner.run_acs03(dataclasses.replace(runner.default_registration(),
                                                      seeds=(11, 23, 37)), feasible_n=20)
        self.assertIn(report["overall"], machine.STATES)
        self.assertEqual(report["overall"], report["machine"]["state"])

    def test_mechanism_verdict_separates_frozen_design_from_deployed_code(self):
        report = runner.run_acs03(dataclasses.replace(runner.default_registration(),
                                                      seeds=(11, 23, 37)), feasible_n=20)
        verdict = report["mechanism_verdict"]
        self.assertIn("orthogonality_under_freeze", verdict)
        self.assertIn("deployed_scorers_affine", verdict)
        self.assertEqual(verdict["passed"],
                         verdict["orthogonality_under_freeze"] and
                         not verdict["deployed_scorers_affine"])

    def test_a_failed_gate_produces_blocked_and_no_mechanism_work(self):
        original = runner.run_gate
        runner.run_gate = lambda mode="literal": {"mode": mode, "metrics": {}, "status": "failed"}
        try:
            report = runner.run_acs03(dataclasses.replace(runner.default_registration(),
                                                          seeds=(11, 23, 37)))
        finally:
            runner.run_gate = original
        self.assertEqual(report["overall"], "BLOCKED")
        self.assertIsNone(report["orth"])
        self.assertIsNone(report["audit"])


if __name__ == "__main__":
    unittest.main()