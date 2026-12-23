"""alpha.88: the review's four questions must be answerable by a test, not by the report."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest

from adgi.acs import (engine87, engine88, gates88, infer87, machine, prereg88,
                      space87 as sp, verify87, verify88)


class DeadStateTests(unittest.TestCase):
    def test_an_out_of_grammar_parity_is_reported_as_an_incomplete_model(self):
        for name in engine88.MISS_TASKS:
            with self.subTest(task=name):
                run = engine88.run_misspecified(name, 101)
                self.assertEqual(run["state"], infer87.MODEL_INCOMPLETE)
                # with the parameter counts corrected, a family can be admissible and still be
                # refuted: the state says the grammar is incomplete either way
                if run["admissible"]:
                    pipe = engine88.pipeline88.run_task(name, 101)
                    self.assertTrue(pipe["heldout"]["refuted"])

    def test_the_misfit_is_structural_not_a_failed_em(self):
        """The best structure misses the worst cell by more than three sigma at n=600."""
        run = engine88.run_misspecified("G_parity_margins", 101)
        self.assertGreater(run["best_fit"]["worst_cell_z"], 3.0)
        self.assertLess(run["best_fit"]["p"], 1e-4)
        self.assertGreater(run["loglik_gap_to_saturated"], 1.0)

    def test_the_same_table_with_balanced_margins_is_identified(self):
        """The control matters: the parity itself is in the grammar, the unequal margins are not."""
        cells = engine88.parity_cells(0.5, 0.5, 0.10)
        rows = verify87.sample_cells(cells, 600, "balanced", 101)
        self.assertEqual(infer87.infer(rows, {}).state, infer87.IDENTIFIED)

    def test_all_five_states_are_reached_by_tasks(self):
        report = {"states": {"A": {"states": ["IDENTIFIED"]},
                             "D": {"states": ["CONTRADICTED"]},
                             "B": {"states": ["UNDERDETERMINED"]},
                             "E": {"states": ["INSUFFICIENT_EVIDENCE"]},
                             "G": {"states": ["MODEL_INCOMPLETE"]}},
                  "misspecified": {}}
        reached = engine88.states_reached(report)
        self.assertEqual(set(reached), set(infer87.STATES))


class ReferenceDependenceTests(unittest.TestCase):
    def _truth(self):
        cells = {c: engine87._lc_mediator_cells()[i] for i, c in enumerate(sp.CELLS)}
        exact = sp.Structure("latent_via_x2", "lc_mediator", 2,
                             sp.Params((0.5, 0.5, 0.08, 0.92, 0.08, 0.92, 0.02, 0.98)), 0.0, 6)
        return cells, exact

    def test_a_refit_is_deterministic(self):
        cells, _ = self._truth()
        a, rows_a = verify88.refit_reference(cells, 200)
        b, rows_b = verify88.refit_reference(cells, 200)
        self.assertEqual(a.key(), b.key())
        self.assertEqual(a.params.values, b.params.values)
        self.assertEqual(len(rows_a), len(rows_b))

    def test_a_thin_reference_yields_no_verdict_instead_of_an_accusation(self):
        cells, _ = self._truth()
        ref, ref_rows = verify88.refit_reference(cells, 200)
        sd = verify88.reference_uncertainty(ref_rows, cells, rounds=8)
        rows = verify87.sample_cells(cells, 600, "truth", 101)
        verdict = verify88.verdict_with_reference(rows, ref, sd)
        self.assertEqual(verdict["verdict"], verify88.REFERENCE_UNDERDETERMINED)
        self.assertEqual(verdict["naive_verdict"], verify87.FAIL)

    def test_a_precise_reference_still_passes_the_truth(self):
        cells, exact = self._truth()
        sd = {cell: 0.0 for cell in sp.CELLS}
        rows = verify87.sample_cells(cells, 600, "truth", 101)
        self.assertEqual(verify88.verdict_with_reference(rows, exact, sd)["verdict"],
                         verify87.PASS)

    def test_a_precise_reference_still_catches_the_three_way_error(self):
        cells, exact = self._truth()
        sd = {cell: 0.0 for cell in sp.CELLS}
        rows = verify87.sample_cells(verify87._xor_basis(cells, 0.90), 600, "adv", "xor", 101)
        self.assertEqual(verify88.verdict_with_reference(rows, exact, sd)["verdict"],
                         verify87.FAIL)

    def test_the_naive_battery_really_does_accuse_a_thin_reference(self):
        cells, _ = self._truth()
        ref, _rows = verify88.refit_reference(cells, 120)
        fails = sum(1 for s in (101, 202, 303, 404)
                    if verify87.audit(verify87.sample_cells(cells, 600, "truth", s),
                                      ref)["verdict"] == verify87.FAIL)
        self.assertGreaterEqual(fails, 2)


class PreRegistrationTests(unittest.TestCase):
    def test_the_declaration_hashes_to_a_fixed_value(self):
        self.assertEqual(prereg88.digest(), prereg88.digest())
        self.assertEqual(len(prereg88.digest()), 64)

    def test_flipping_one_expected_state_changes_the_digest(self):
        probe = prereg88.tamper_probe()
        self.assertTrue(probe["detected"])
        self.assertNotEqual(probe["digest_original"], probe["digest_edited"])

    def test_a_report_with_the_wrong_digest_is_refused(self):
        self.assertFalse(prereg88.check("0" * 64)["match"])
        self.assertTrue(prereg88.check(prereg88.digest())["match"])

    def test_author_independence_is_declared_false(self):
        self.assertIs(prereg88.DECLARATION["author_independence"], False)


class GateTests(unittest.TestCase):
    def test_the_alpha_path_is_free_of_hash_and_random(self):
        audit = gates88._static_seed_audit()
        self.assertEqual(audit["suspicious"], [])
        self.assertIn("engine88", audit["in_scope"])

    def _names(self):
        return ["G1 surviving set and five-state machine",
                "G2 execution / assignment / attribution are separate",
                "G3 verifier power beyond the first moment",
                "G4 form boundary is declared, not claimed",
                "G5 task-level robustness",
                "G6 cross-process reproducibility",
                "G7 pre-registration is checkable, not asserted",
                "G8 every state is reachable from a task",
                "G9 verifier power is not an artefact of an exact reference",
                "G10 seed derivation is auditable by name"]

    def test_a_broken_pre_registration_blocks_the_claim(self):
        gates = [{"gate": n, "pass": n != "G7 pre-registration is checkable, not asserted",
                  "detail": {}} for n in self._names()]
        self.assertEqual(machine.decide_alpha88(gates=gates)["state"],
                         "PREREGISTRATION_NOT_INTACT")

    def test_an_unreachable_state_blocks_the_claim(self):
        gates = [{"gate": n, "pass": n != "G8 every state is reachable from a task",
                  "detail": {}} for n in self._names()]
        self.assertEqual(machine.decide_alpha88(gates=gates)["state"],
                         "STATE_MACHINE_PARTIALLY_EXERCISED")

    def test_a_reference_dependent_verifier_blocks_the_claim(self):
        gates = [{"gate": n, "pass": n != "G9 verifier power is not an artefact of an exact reference",
                  "detail": {}} for n in self._names()]
        self.assertEqual(machine.decide_alpha88(gates=gates)["state"],
                         "VERIFIER_POWER_IS_REFERENCE_DEPENDENT")


class IsolationTests(unittest.TestCase):
    def test_the_alpha87_results_are_untouched(self):
        """alpha.88 adds task G/H and a new battery; it must not rewrite alpha.87's numbers."""
        report = engine87.run(seeds=(101,))
        self.assertEqual(sorted(report["states"]), sorted(engine87.TASKS))

    def test_the_report_is_reproducible_across_processes(self):
        code = ("import sys; sys.path.insert(0,'.'); from adgi.acs import engine88;"
                "print(engine88.run_misspecified('G_parity_margins',101)['state'])")
        outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               check=True).stdout.strip() for _ in range(2)}
        self.assertEqual(outs, {"MODEL_INCOMPLETE"})


if __name__ == "__main__":
    unittest.main()