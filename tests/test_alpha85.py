"""Tests for alpha.85: execution provenance, open hypothesis space, budget accounting, stopping."""
from __future__ import annotations

import functools
import unittest

from adgi.acs import (audit85, budget85, engine85, gates85, machine, openworld85)


@functools.lru_cache(maxsize=1)
def _gates():
    return {g["gate"]: g for g in gates85.run_gates()["gates"]}


class ExecutionTests(unittest.TestCase):
    def test_no_record_means_no_interventional_claim(self):
        state = audit85.classify(None, shrank=True)
        self.assertEqual(state, audit85.EXECUTION_UNKNOWN)
        self.assertFalse(audit85.may_update(state))
        self.assertFalse(audit85.as_interventional(state))

    def test_a_certified_but_uninformative_experiment_is_not_a_failure(self):
        record = audit85.ExecutionRecord("a1", "x1", 1, True, "ledger:complete")
        self.assertEqual(audit85.classify(record, shrank=False),
                         audit85.EXECUTED_UNINFORMATIVE)
        self.assertTrue(audit85.as_interventional(audit85.EXECUTED_UNINFORMATIVE))

    def test_a_recorded_non_application_is_a_retry_not_evidence(self):
        record = audit85.ExecutionRecord("a2", "x1", 1, False, "ledger:complete")
        state = audit85.classify(record, shrank=False)
        self.assertEqual(state, audit85.EXECUTION_FAILED)
        self.assertTrue(audit85.may_retry(state))
        self.assertFalse(audit85.may_update(state))

    def test_the_old_heuristic_conflates_two_causes(self):
        """Non-shrinkage was read as non-execution; both states are reachable from one observation."""
        self.assertEqual(audit85.statistical_guess(False), audit85.EXECUTION_UNKNOWN)
        record = audit85.ExecutionRecord("a3", "x1", 1, True, "ledger:complete")
        self.assertEqual(audit85.classify(record, shrank=False),
                         audit85.EXECUTED_UNINFORMATIVE)
        self.assertNotEqual(audit85.statistical_guess(False), audit85.EXECUTED_UNINFORMATIVE)

    def test_a_lossy_ledger_drops_records_without_inventing_them(self):
        ledger = audit85.AuditLedger("lossy", 1.0, 1)
        ledger.record("a", "x1", 1, True)
        self.assertIsNone(ledger.lookup("a"))

    def test_an_absent_channel_never_certifies_anything(self):
        ledger = audit85.AuditLedger("absent")
        ledger.record("a", "x1", 1, True)
        self.assertIsNone(ledger.lookup("a"))
        self.assertEqual(ledger.issued(), 0)


class OpenSpaceTests(unittest.TestCase):
    def test_the_confounded_task_defeats_every_deterministic_candidate(self):
        task = engine85.TASKS["confounded"]
        rows = engine85.observe(task, 101)
        best = max(openworld85.accuracy(h, rows) for h in openworld85.DETERMINISTIC)
        self.assertLess(best, 0.90)

    def test_an_executed_experiment_that_empties_the_space_reports_incomplete(self):
        task = engine85.TASKS["confounded"]
        rows = engine85.observe(task, 101)
        batch = engine85.run_do(task, "x1", 1, 101)["rows"]
        verdict = openworld85.assess(list(openworld85.DETERMINISTIC), rows, batch)
        self.assertEqual(verdict["state"], openworld85.MODEL_INCOMPLETE)

    def test_a_noisy_but_explainable_task_is_not_called_incomplete(self):
        task = engine85.TASKS["decoy"]
        rows = engine85.observe(task, 101)
        batch = engine85.run_do(task, "z", 1, 101)["rows"]
        verdict = openworld85.assess(list(openworld85.DETERMINISTIC), rows, batch)
        self.assertNotEqual(verdict["state"], openworld85.MODEL_INCOMPLETE)

    def test_the_latent_family_must_beat_the_old_space_on_unseen_data(self):
        task = engine85.TASKS["confounded"]
        rows = engine85.observe(task, 101)
        model = openworld85.fit_latent(rows)
        fresh = engine85.run_do(task, "x1", 1, 303)["rows"]
        check = openworld85.verify_expansion(model, fresh, list(openworld85.DETERMINISTIC))
        self.assertTrue(check["accepted"])
        self.assertGreater(check["advantage"], 0.05)

    def test_the_latent_model_predicts_its_own_interventional_null(self):
        model = openworld85.LatentModel(0.85, 0.85)
        self.assertLess(model.interventional_gap(), 1e-9)

    def test_a_good_fit_without_a_gap_is_not_decisive(self):
        task = engine85.TASKS["confounded"]
        self.assertFalse(engine85.decisive(engine85.observe(task, 101)))
        settled = engine85.TASKS["settled"]
        self.assertTrue(engine85.decisive(engine85.observe(settled, 101)))


class ControlTests(unittest.TestCase):
    def test_the_settled_task_costs_nothing(self):
        result = engine85.run_task("settled", "F", 101)
        self.assertEqual(result["outcome"], "correct")
        self.assertLess(result["cost"]["total"], 0.5)

    def test_an_unidentifiable_design_is_refused_before_it_is_paid_for(self):
        result = engine85.run_task("unidentifiable", "F", 101)
        self.assertEqual(result["outcome"], "abstain")
        self.assertLess(result["cost"]["total"], 0.5)
        self.assertEqual(result["execution_states"], [])

    def test_an_experiment_worth_less_than_its_price_is_not_run(self):
        result = engine85.run_task("expensive", "F", 101)
        self.assertEqual(result["stopped_reason"], "not_worth_it")
        self.assertEqual(result["cost"]["experiment"], 0.0)

    def test_without_a_record_the_case_is_left_open(self):
        result = engine85.run_task("audit_absent", "F", 101)
        self.assertEqual(result["outcome"], "abstain")
        self.assertEqual(result["stopped_reason"], "unverifiable")
        self.assertIn(audit85.EXECUTION_UNKNOWN, result["execution_states"])

    def test_the_autonomous_arm_is_never_confidently_wrong(self):
        for task in engine85.TASKS:
            for seed in (101, 303, 505):
                self.assertNotEqual(engine85.run_task(task, "F", seed)["outcome"], "wrong",
                                    msg=f"{task}/{seed}")

    def test_controls_do_answer_the_confounded_task_and_are_wrong(self):
        for arm in "ABCDE":
            result = engine85.run_task("confounded", arm, 101)
            self.assertEqual(result["outcome"], "wrong")
            self.assertEqual(result["claim"], "x1")


class BudgetTests(unittest.TestCase):
    def test_every_unit_is_kept_separate(self):
        ledger = budget85.CostLedger()
        ledger.charge_experiment(2.0)
        ledger.charge_experiment(2.0, retry=True)
        ledger.charge_computation(10, 1)
        ledger.charge_revision(3)
        ledger.charge_verification(2)
        d = ledger.as_dict()
        self.assertEqual((d["experiment"], d["retry"]), (2.0, 2.0))
        self.assertAlmostEqual(d["revision"], 3.0)
        self.assertAlmostEqual(d["total"], 2.0 + 2.0 + 0.02 + 3.0 + 1.0, places=6)

    def test_cost_per_correct_uses_every_task_not_only_successes(self):
        episodes = [
            {"outcome": "correct", "cost": {"total": 1.0}, "budget_exhausted": False},
            {"outcome": "wrong", "cost": {"total": 9.0}, "budget_exhausted": True},
        ]
        summary = budget85.summarise(episodes)
        self.assertEqual(summary["cost_per_correct"], 10.0)
        self.assertEqual(summary["success_only_mean_cost"], 1.0)
        self.assertEqual(summary["wrong"], 1)
        self.assertEqual(summary["wasted_budget_share"], 0.9)


class GateTests(unittest.TestCase):
    def test_execution_gate_reports_what_the_old_heuristic_got_wrong(self):
        detail = _gates()["G1 execution identifiability"]["detail"]
        self.assertGreater(detail["alpha84_heuristic_errors"], 0)
        self.assertTrue(detail["unknown_never_updates"])

    def test_the_space_gate_needs_both_detection_and_verification(self):
        detail = _gates()["G2 open hypothesis space"]["detail"]
        self.assertEqual(detail["incompleteness_detected"], detail["F_episodes"])
        self.assertEqual(detail["expansion_verified"], detail["F_episodes"])
        self.assertEqual(detail["control_confidently_wrong"], detail["control_episodes"])

    def test_the_utility_advantage_survives_the_weight_sweep(self):
        robustness = gates85.run_gates()["robustness"]
        self.assertTrue(robustness["F_always_ahead"])
        for weight, row in robustness["sweep"].items():
            self.assertGreater(row["F_minus_E"], 0.0, msg=f"cost weight {weight}")

    def test_a_weight_dependent_advantage_blocks_the_verdict(self):
        gates = [dict(g) for g in gates85.run_gates()["gates"]]
        verdict = machine.decide_alpha85(gates=gates,
                                         robustness={"F_always_ahead": False})
        self.assertEqual(verdict["state"], "UTILITY_IS_A_WEIGHT_CHOICE")

    def test_the_upstream_failure_states_are_distinct(self):
        gates = [dict(g) for g in gates85.run_gates()["gates"]]
        gates[1]["pass"] = False
        self.assertEqual(machine.decide_alpha85(gates=gates)["state"],
                         "SPACE_INCOMPLETENESS_UNDETECTED")

    def test_the_polarity_result_stays_unresolved_in_the_lineage(self):
        inherited = gates85.run_gates()["inherited"]
        self.assertFalse(inherited["alpha.84_polarity"]["polarity_identifiable"])
        self.assertEqual(inherited["alpha.84_efficiency"], "FAIL, not reopened")


class PreregistrationTests(unittest.TestCase):
    def test_the_registration_is_frozen(self):
        prereg = gates85.PREREGISTRATION
        self.assertEqual(prereg["min_effect"], 0.10)
        self.assertEqual(prereg["primary_comparison"], ["F", "E"])
        self.assertEqual(prereg["multiplicity"], "holm")
        self.assertEqual(len(prereg["tasks"]), 8)
        self.assertEqual(prereg["seeds"], sorted(set(prereg["seeds"])))

    def test_the_stopping_rule_is_stated_in_units_that_match(self):
        self.assertEqual(gates85.PREREGISTRATION["value_of_resolution"],
                         engine85.VALUE_OF_RESOLUTION)
        self.assertIn("info_gain_fraction", gates85.PREREGISTRATION["stopping_rule"])


if __name__ == "__main__":
    unittest.main()