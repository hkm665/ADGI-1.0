"""alpha.88 round two: the sixteen review items, each one a test that can fail.

The tests here are written against the *defects*, not against the fix. A defect that returns makes
a test go red, and a fix that only looks like a fix does not turn it green.
"""
from __future__ import annotations

import unittest

from adgi.acs import (attrib88, engine88, gates88, infer88, infer87, pipeline88, prereg88,
                      space88, space87 as sp)


def _clean_trial(n=400, applied_share=1.0, x1_effect=0.4):
    rows, allocs = [], []
    for i in range(n):
        arm = i % 2
        allocs.append(attrib88.Allocation(i, "x1", arm, 0.5))
        applied = arm if (i / n) < applied_share else 1 - arm
        p = 0.10 + x1_effect * applied
        rows.append(attrib88.UnitRow(i, applied, 0, 1 if (i * 37 % 100) / 100 < p else 0, arm))
    return rows, allocs


class AttributionGateTests(unittest.TestCase):
    """Items 1, 5, 15: no causal warrant without controls, an independent ledger and a target."""

    def test_missing_placebo_is_a_blocker_not_a_default(self):
        rows, allocs = _clean_trial()
        rec = attrib88.attribute(attrib88.Execution("x1", 1, True, 1.0), rows, allocs, 0.5,
                                 placebo=None, negative_control=(0.0, 0.02))
        self.assertIn(attrib88.PLACEBO_MISSING, rec.blockers)
        self.assertNotEqual(rec.stage, attrib88.CAUSALLY_ATTRIBUTED)

    def test_missing_negative_control_is_a_blocker(self):
        rows, allocs = _clean_trial()
        rec = attrib88.attribute(attrib88.Execution("x1", 1, True, 1.0), rows, allocs, 0.5,
                                 placebo=(0.0, 0.02), negative_control=None)
        self.assertIn(attrib88.NEGATIVE_CONTROL_MISSING, rec.blockers)

    def test_an_executor_that_reports_full_compliance_cannot_pass_on_its_own_word(self):
        """Item 5: the ledger says 40%, the executor says 95%."""
        rows, allocs = _clean_trial(applied_share=0.4)
        rec = attrib88.attribute(attrib88.Execution("x1", 1, True, 0.95), rows, allocs, 0.5,
                                 placebo=(0.0, 0.02), negative_control=(0.0, 0.02))
        self.assertIn(attrib88.EXECUTOR_REPORT_INCONSISTENT, rec.blockers)
        self.assertEqual(rec.detail["ledger_compliance"], 0.4)

    def test_an_honest_report_with_a_broken_ledger_is_also_caught(self):
        rows, allocs = _clean_trial(applied_share=0.4)
        rec = attrib88.attribute(attrib88.Execution("x1", 1, True, 0.40), rows, allocs, 0.5,
                                 placebo=(0.0, 0.02), negative_control=(0.0, 0.02))
        self.assertIn(attrib88.EXECUTION_FAILED, rec.blockers)

    def test_a_unit_outside_the_ledger_breaks_the_chain(self):
        """Item 15: the check is per unit, not per marginal proportion."""
        rows, allocs = _clean_trial()
        broken = list(rows)
        broken[0] = attrib88.UnitRow(999, broken[0].x1, 0, broken[0].y, broken[0].assigned)
        rec = attrib88.attribute(attrib88.Execution("x1", 1, True, 1.0), broken, allocs, 0.5,
                                 placebo=(0.0, 0.02), negative_control=(0.0, 0.02))
        self.assertIn(attrib88.UNIT_LEDGER_MISMATCH, rec.blockers)

    def test_the_executed_variable_is_checked_against_the_one_measured(self):
        rows, allocs = _clean_trial()
        rec = attrib88.attribute(attrib88.Execution("x1", 1, True, 1.0), rows, allocs, 0.5,
                                 placebo=(0.0, 0.02), negative_control=(0.0, 0.02),
                                 target=("x2", 1))
        self.assertIn(attrib88.TARGET_MISMATCH, rec.blockers)


class ThreeStateAttributionTests(unittest.TestCase):
    """CHATGPT-0002 item 2: a control that cannot decide is neither a pass nor a refutation."""

    def test_an_underpowered_placebo_is_unresolved(self):
        rows, allocs = _clean_trial()
        rec = attrib88.attribute(attrib88.Execution("x1", 1, True, 1.0), rows, allocs, 0.5,
                                 placebo=(0.02, 0.30), negative_control=(0.0, 0.02))
        self.assertEqual(rec.detail["verdict"], attrib88.UNRESOLVED)
        self.assertIn(attrib88.PLACEBO_UNDERPOWERED, rec.blockers)

    def test_a_missing_control_is_unresolved_not_a_refutation(self):
        rows, allocs = _clean_trial()
        rec = attrib88.attribute(attrib88.Execution("x1", 1, True, 1.0), rows, allocs, 0.5,
                                 placebo=None, negative_control=(0.0, 0.02))
        self.assertEqual(rec.detail["verdict"], attrib88.UNRESOLVED)

    def test_a_placebo_that_moves_is_a_refutation(self):
        rows, allocs = _clean_trial()
        rec = attrib88.attribute(attrib88.Execution("x1", 1, True, 1.0), rows, allocs, 0.5,
                                 placebo=(0.20, 0.03), negative_control=(0.0, 0.02))
        self.assertEqual(rec.detail["verdict"], attrib88.NOT_ATTRIBUTED)

    def test_unresolved_is_never_promoted_and_is_counted(self):
        run = pipeline88.run_task("L_placebo_underpowered", 101)
        self.assertEqual(run["measurements_used"], [])
        self.assertIn("do(x1=1)", run["measurements_undecided"])
        self.assertIn("do(x1=1)", run["attribution"])
        self.assertEqual(run["attribution"]["do(x1=1)"]["verdict"], attrib88.UNRESOLVED)
        self.assertEqual(run["state"], infer87.UNDERDETERMINED)


class ParameterCountTests(unittest.TestCase):
    """Item 2: three k's were counted where four k's minus one are estimated."""

    def test_latent_class_counts_its_emissions(self):
        rows = [attrib88.UnitRow(i, i & 1, (i >> 1) & 1, (i & 1) ^ ((i >> 1) & 1), None)
                for i in range(400)]
        structs = {s.key(): s for s in space88.grammar(rows, True)}
        for key, s in structs.items():
            if key.startswith("lc:latent_common:k2"):
                self.assertEqual(s.n_params, 7)
            if key.startswith("lc:latent_common:k3"):
                self.assertEqual(s.n_params, 11)
            if key.startswith("lc_mediator:") and key.endswith("k2"):
                self.assertEqual(s.n_params, 7)
            if key.startswith("lc_mediator:") and key.endswith("k3"):
                self.assertEqual(s.n_params, 10)


class UndefinedTestTests(unittest.TestCase):
    """Item 3 and the df=0 trap: an undefined test may not be sharpened into a strict one."""

    def test_a_saturated_family_carries_no_p_value(self):
        probe = infer88.admissibility_probe()
        self.assertTrue(probe["df_zero_is_untestable"])
        self.assertTrue(probe["df_zero_has_no_p"])

    def test_no_df_floor_remains_in_the_inference_source(self):
        import ast
        import pathlib
        src = (pathlib.Path(infer88.__file__).parent / "infer88.py").read_text()
        bad = [n.lineno for n in ast.walk(ast.parse(src))
               if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "max"
               and "df" in ast.unparse(n) and any(isinstance(a, ast.Constant) and a.value == 1
                                                  for a in n.args)]
        self.assertEqual(bad, [])


class ClosedLoopTests(unittest.TestCase):
    """Items 4, 6, 16: the search runs only on measurements that earned a causal warrant."""

    def test_a_broken_executor_loses_its_measurement(self):
        run = pipeline88.run_task("D_broken_executor", 101)
        self.assertIn("EXECUTOR_REPORT_INCONSISTENT",
                      run["measurements_blocked"]["do(x1=1)"]["blockers"])
        self.assertEqual(run["measurements_used"], [])
        self.assertEqual(run["state"], infer87.UNDERDETERMINED)

    def test_a_placebo_that_moves_loses_its_measurement(self):
        run = pipeline88.run_task("J_placebo_moves", 101)
        self.assertIn("PLACEBO_NOT_NULL", run["measurements_blocked"]["do(x1=1)"]["blockers"])
        self.assertEqual(run["state"], infer87.UNDERDETERMINED)

    def test_every_task_denominates_its_expected_state_before_the_run(self):
        declared = prereg88.DECLARATION["tasks"]
        self.assertEqual(set(declared), set(pipeline88.TASKS))

    def test_the_state_matrix_is_what_the_report_claims(self):
        matrix = engine88.pipeline_matrix()
        self.assertEqual(set(matrix), set(pipeline88.TASKS))
        self.assertIn("INSUFFICIENT_EVIDENCE", {s for v in matrix.values() for s in v["states"]})


class HonestVerdictTests(unittest.TestCase):
    """The correction is allowed to cost the headline; the gates must say so."""

    @classmethod
    def setUpClass(cls):
        cls.report = engine88.run()
        cls.gates = gates88.evaluate(cls.report, prereg88.digest())

    def test_parity_is_never_called_identified_without_the_gate_noticing(self):
        rate = self.report["pipeline"]["G_parity_margins"]["state_agreement"].get("IDENTIFIED", 0.0)
        gate = [g for g in self.gates if g["gate"].startswith("G13")][0]
        self.assertEqual(gate["detail"]["parity_identified_rate"]["G_parity_margins"], rate)
        if rate > 0:
            self.assertFalse(gate["pass"])

    def test_the_closed_loop_rebuilds_in_a_second_process(self):
        gate = [g for g in self.gates if g["gate"].startswith("G14")][0]
        self.assertEqual(gate["detail"]["digest_subprocess"], gate["detail"]["digest_local"],
                         gate["detail"].get("error"))
        self.assertTrue(gate["pass"])

    def test_the_verdict_names_the_weakening(self):
        from adgi.acs import machine
        decision = machine.decide_alpha88(gates=self.gates, report=self.report)
        self.assertIn(decision["state"],
                      {"IDENTIFICATION_NOT_ROBUST_AFTER_PARAMETER_CORRECTION",
                       "IDENTIFIABILITY_SUPPORTED_FORM_GENERATION_NOT_ESTABLISHED"})


if __name__ == "__main__":
    unittest.main()