"""alpha.87: the machine must be able to say "more than one of these is still alive"."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest

from adgi.acs import attrib87, engine87, infer87, machine, space87 as sp, verify87


class StateMachineTests(unittest.TestCase):
    def test_the_five_states_are_distinct(self):
        self.assertEqual(len(set(infer87.STATES)), 5)
        self.assertIn(infer87.UNDERDETERMINED, infer87.STATES)
        self.assertIn(infer87.MODEL_INCOMPLETE, infer87.STATES)

    def test_one_structure_means_identified(self):
        task = engine87.TASK_TABLE["A_separable"]
        verdict = infer87.infer(engine87.observe(task, 101), engine87.measure(task, 101))
        self.assertEqual(verdict.state, infer87.IDENTIFIED)
        self.assertEqual(len(verdict.survivors), 1)

    def test_no_experiment_means_underdetermined(self):
        task = engine87.TASK_TABLE["B_obs_only"]
        verdict = infer87.infer(engine87.observe(task, 101), {})
        self.assertEqual(verdict.state, infer87.UNDERDETERMINED)
        self.assertGreater(len(verdict.survivors), 1)

    def test_two_structures_one_behaviour_is_still_underdetermined(self):
        """Behavioural equivalence is not identification of the mechanism."""
        task = engine87.TASK_TABLE["C_equivalence"]
        verdict = infer87.infer(engine87.observe(task, 101), engine87.measure(task, 101))
        self.assertEqual(verdict.state, infer87.UNDERDETERMINED)
        self.assertEqual(len(verdict.evidence["behavioural_classes"]), 1)

    def test_small_sample_refuses_rather_than_guesses(self):
        task = engine87.TASK_TABLE["E_underpowered"]
        verdict = infer87.infer(engine87.observe(task, 101), {})
        self.assertEqual(verdict.state, infer87.INSUFFICIENT_EVIDENCE)

    def test_an_empty_grammar_is_a_missing_model_not_a_negative_answer(self):
        rows = engine87.observe(engine87.TASK_TABLE["A_separable"], 101)
        verdict = infer87.infer(rows, {}, grammar=[])
        self.assertEqual(verdict.state, infer87.MODEL_INCOMPLETE)

    def test_contradicted_is_not_the_same_as_incomplete(self):
        task = engine87.TASK_TABLE["D_inconsistent"]
        verdict = infer87.infer(engine87.observe(task, 101), engine87.measure(task, 101))
        self.assertEqual(verdict.state, infer87.CONTRADICTED)
        self.assertTrue(verdict.admissible, "something did fit the observations")
        self.assertFalse(verdict.survivors)


class EquivalenceTests(unittest.TestCase):
    def test_the_copy_and_the_mediator_predict_the_same_observations(self):
        rows = engine87.observe(engine87.TASK_TABLE["A_separable"], 101)
        a = sp.fit_mediator(rows, 2)
        b = sp.fit_proxy(rows, 2)
        for cell in sp.CELLS:
            self.assertAlmostEqual(a.predict_obs()[cell], b.predict_obs()[cell], places=9)

    def test_but_they_differ_under_do(self):
        rows = engine87.observe(engine87.TASK_TABLE["A_separable"], 101)
        marg = sp._marginals(sp._counts(rows))
        a = sp.fit_mediator(rows, 2)
        b = sp.fit_proxy(rows, 2)
        self.assertGreater(abs(a.predict_do("x2", 1, marg) - b.predict_do("x2", 1, marg)), 0.4)
        self.assertAlmostEqual(a.predict_obs()[sp.CELLS[0]], b.predict_obs()[sp.CELLS[0]], places=9)


class AttributionTests(unittest.TestCase):
    def _run(self, **kw):
        alloc, rows = engine87.trial(101, **{k: v for k, v in kw.items()
                                             if k in ("with_assignment", "assigned_share",
                                                      "delivered_share")})
        ex = attrib87.Execution("x1", 1, kw.get("acked", True), kw.get("applied", 0.95))
        return attrib87.attribute(ex, rows, allocations=None if kw.get("drop_alloc") else alloc,
                                  declared_prob=None if kw.get("drop_alloc")
                                  else kw.get("assigned_share", 0.5),
                                  placebo=kw.get("placebo"),
                                  negative_control=kw.get("negative_control"),
                                  batch_agreement=kw.get("batch_agreement"))

    def test_a_clean_trial_is_attributed(self):
        self.assertEqual(self._run().stage, attrib87.CAUSALLY_ATTRIBUTED)

    def test_two_agreeing_batches_are_not_an_attribution(self):
        record = self._run(with_assignment=False, batch_agreement=True)
        self.assertNotEqual(record.stage, attrib87.CAUSALLY_ATTRIBUTED)
        self.assertEqual(record.stage, attrib87.APPLIED)
        self.assertIn(attrib87.ALLOCATION_MISSING, record.blockers)

    def test_batch_agreement_is_recorded_and_ignored(self):
        agreed = self._run(batch_agreement=True)
        disagreed = self._run(batch_agreement=False)
        self.assertEqual(agreed.stage, disagreed.stage)
        self.assertTrue(agreed.detail["batch_agreement_ignored"])

    def test_a_placebo_that_moves_blocks_the_claim(self):
        record = self._run(placebo=(0.12, 0.03))
        self.assertIn(attrib87.PLACEBO_NOT_NULL, record.blockers)
        self.assertEqual(record.stage, attrib87.EFFECT_OBSERVED)

    def test_drift_in_the_negative_control_blocks_the_claim(self):
        record = self._run(negative_control=(0.14, 0.03))
        self.assertIn(attrib87.NEGATIVE_CONTROL_NOT_NULL, record.blockers)

    def test_delivered_share_must_match_the_assignment(self):
        record = self._run(assigned_share=0.5, delivered_share=0.75)
        self.assertIn(attrib87.ALLOCATION_MISMATCH, record.blockers)

    def test_a_forged_executor_never_leaves_the_second_stage(self):
        record = self._run(applied=0.40)
        self.assertEqual(record.stage, attrib87.ACKNOWLEDGED)
        self.assertIn(attrib87.EXECUTION_FAILED, record.blockers)


class VerifierTests(unittest.TestCase):
    def _truth(self):
        cells = {c: engine87._lc_mediator_cells()[i] for i, c in enumerate(sp.CELLS)}
        ref = sp.Structure("latent_via_x2", "lc_mediator", 2,
                           sp.Params((0.5, 0.5, 0.08, 0.92, 0.08, 0.92, 0.02, 0.98)), 0.0, 6)
        return cells, ref

    def test_the_mean_only_verifier_cannot_see_a_pure_three_way_error(self):
        cells, ref = self._truth()
        adv = verify87._xor_basis(cells, 0.90)
        rows = verify87.sample_cells(adv, 600, "adv", "xor", 101)
        self.assertEqual(verify87.audit_mean_only(rows, ref)["verdict"], verify87.PASS)
        self.assertEqual(verify87.audit(rows, ref)["verdict"], verify87.FAIL)

    def test_the_battery_does_not_reject_the_truth(self):
        cells, ref = self._truth()
        for seed in (101, 202, 303):
            rows = verify87.sample_cells(cells, 600, "truth", seed)
            self.assertNotEqual(verify87.audit(rows, ref)["verdict"], verify87.FAIL)

    def test_the_battery_admits_when_it_has_no_power(self):
        cells, ref = self._truth()
        rows = verify87.sample_cells(cells, 30, "truth", 101)
        self.assertEqual(verify87.audit(rows, ref)["verdict"], verify87.POWER_INSUFFICIENT)


class ReproducibilityTests(unittest.TestCase):
    def test_stable_seed_does_not_move_between_processes(self):
        code = ("import sys; sys.path.insert(0,'.');"
                "from adgi.acs.space87 import stable_seed;"
                "print(stable_seed('task',101,'x1'))")
        outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               check=True).stdout.strip() for _ in range(2)}
        self.assertEqual(len(outs), 1)
        self.assertEqual(int(outs.pop()), sp.stable_seed("task", 101, "x1"))

    def test_stable_seed_does_not_depend_on_string_hashing(self):
        self.assertEqual(sp.stable_seed("a", 1), sp.stable_seed("a", 1))
        self.assertNotEqual(sp.stable_seed("a", 1), sp.stable_seed("a", 2))


class EngineTests(unittest.TestCase):
    def test_all_six_tasks_reach_their_expected_state_at_seed_101(self):
        for name in engine87.TASKS:
            with self.subTest(task=name):
                self.assertTrue(engine87.run_task(name, 101)["correct"])

    def test_the_single_shot_baseline_makes_hard_errors(self):
        hard = [engine87.run_task(name, 101)["hard_error"] for name in engine87.TASKS
                if engine87.TASK_TABLE[name].expected_state != infer87.IDENTIFIED]
        self.assertTrue(any(hard))

    def test_the_grammar_is_declared_and_bounded(self):
        rows = engine87.observe(engine87.TASK_TABLE["A_separable"], 101)
        narrow = {s.family for s in sp.grammar(rows, wide=False)}
        self.assertNotIn("threshold", narrow)
        self.assertIn("lc_mediator", narrow)


class VerdictTests(unittest.TestCase):
    def test_a_failed_soundness_gate_blocks_the_claim(self):
        names = ["G1 surviving set and five-state machine",
                 "G2 execution / assignment / attribution are separate",
                 "G3 verifier power beyond the first moment",
                 "G4 form boundary is declared, not claimed",
                 "G5 task-level robustness",
                 "G6 cross-process reproducibility"]
        gates = [{"gate": n, "pass": n != names[0], "detail": {}} for n in names]
        self.assertEqual(machine.decide_alpha87(gates=gates)["state"],
                         "SURVIVING_SET_NOT_MAINTAINED")

    def test_attribution_failure_outranks_a_passing_state_machine(self):
        names = ["G1 surviving set and five-state machine",
                 "G2 execution / assignment / attribution are separate",
                 "G3 verifier power beyond the first moment",
                 "G4 form boundary is declared, not claimed",
                 "G5 task-level robustness",
                 "G6 cross-process reproducibility"]
        gates = [{"gate": n, "pass": n != names[1], "detail": {}} for n in names]
        state = machine.decide_alpha87(gates=gates)["state"]
        self.assertEqual(state, "ATTRIBUTION_STILL_INFERRED_FROM_EXECUTION")

    def test_form_generation_is_never_reported_as_established(self):
        from adgi.acs import gates87
        gates = gates87.evaluate(engine87.run())
        verdict = machine.decide_alpha87(gates=gates)
        self.assertEqual(verdict["capability"]["autonomous_form_generation"], "NOT_ESTABLISHED")


if __name__ == "__main__":
    unittest.main()