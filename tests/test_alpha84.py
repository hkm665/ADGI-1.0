"""Tests for alpha.84: polarity recheck, causal discrimination, intervention selection, revision."""
from __future__ import annotations

import functools
import unittest

from adgi.acs import (causal84, design84, gates84, machine, polarity84, revision84)
from adgi.acs.generators83 import explicit_rule


@functools.lru_cache(maxsize=1)
def _gates():
    return {g["gate"]: g for g in gates84.run_gates()["gates"]}


class PolarityTests(unittest.TestCase):
    @functools.lru_cache(maxsize=1)
    def _audit(self):
        return polarity84.audit(explicit_rule(101, 300))

    def test_a_flat_flag_bit_does_not_break_the_symmetry(self):
        """The reviewer's counterexample: L(h)+1 = L(not h)+1, so nothing is decided."""
        variant = self._audit()["fixed_cost_variant"]
        self.assertTrue(variant["tie_survives"])
        self.assertLess(abs(variant["difference"]), 1e-6)

    def test_the_shipped_coder_charges_only_for_the_unnatural_orientation(self):
        variant = self._audit()["conditional_cost_variant"]
        self.assertTrue(variant["breaks_tie"])
        self.assertAlmostEqual(variant["difference"], 1.0, places=6)

    def test_a_global_label_flip_is_invisible(self):
        flip = self._audit()["label_flip"]
        self.assertFalse(flip["detects_the_flip"])
        self.assertGreater(flip["flipped_accuracy_against_flipped_labels"], 0.9)

    def test_the_report_does_not_claim_identifiable_polarity(self):
        self.assertFalse(self._audit()["polarity_identifiable"])
        self.assertTrue(self._audit()["coding_bug_fixed"])


class DiscriminationTests(unittest.TestCase):
    def test_rivals_are_kept_not_ranked_away(self):
        rows = causal84.observe(causal84.SCENARIOS["equivalence"], 101)
        self.assertEqual(causal84.survivors(rows), ["or(x1,x2)", "xor(x1,x2)"])

    def test_the_decisive_cell_is_the_one_missing_from_the_support(self):
        scenario = causal84.SCENARIOS["equivalence"]
        self.assertNotIn((1, 1), scenario.support)
        batch = causal84.intervene(scenario, "x1", 1, 101)["rows"]
        self.assertEqual(causal84.survivors(batch), ["xor(x1,x2)"])

    def test_the_decoy_wins_on_observation_alone(self):
        rows = causal84.observe(causal84.SCENARIOS["decoy"], 101)
        self.assertEqual(causal84.survivors(rows), ["z"])

    def test_intervening_on_the_effect_overturns_the_decoy(self):
        scenario = causal84.SCENARIOS["decoy"]
        batch = causal84.intervene(scenario, "z", 1, 101)["rows"]
        self.assertIn("xor(x1,x2)", causal84.survivors(batch))

    def test_a_treatment_that_did_not_happen_is_visible_in_the_assignment(self):
        """A failed do(x1) leaves x1 random: the batch looks observational, not interventional."""
        scenario = causal84.SCENARIOS["execution_failure"]
        failed = next(r for r in (causal84.intervene(scenario, "x1", 1, s)
                                  for s in range(40)) if not r["applied"])
        applied = next(r for r in (causal84.intervene(scenario, "x1", 1, s)
                                   for s in range(40)) if r["applied"])
        self.assertEqual({row.x1 for row in applied["rows"]}, {1})
        self.assertEqual({row.x1 for row in failed["rows"]}, {0, 1})


class SelectionTests(unittest.TestCase):
    def test_autonomous_selection_beats_the_cost_blind_rule(self):
        gate = _gates()["G3 identification under ambiguity"]
        self.assertTrue(gate["pass"])
        self.assertGreaterEqual(gate["detail"]["F_minus_E"], 0.10)

    def test_only_the_autonomous_arm_challenges_the_decoy(self):
        rows = [design84.run_episode("decoy", arm, 101) for arm in "ABCDEF"]
        self.assertTrue(rows[5].challenged)
        self.assertFalse(any(r.challenged for r in rows[:5]))
        self.assertTrue(rows[5].identified)

    def test_an_impossible_design_produces_abstention_not_a_guess(self):
        episode = design84.run_episode("unidentifiable", "F", 101)
        self.assertFalse(episode.identified)
        self.assertTrue(episode.declared_undecidable)
        for arm in "ABCDE":
            other = design84.run_episode("unidentifiable", arm, 101)
            self.assertFalse(other.declared_undecidable)

    def test_comparators_are_confidently_wrong_and_the_autonomous_arm_is_not(self):
        detail = _gates()["G4 execution and unidentifiability"]["detail"]
        self.assertEqual(detail["F_confidently_wrong"], 0)
        self.assertTrue(all(v > 0 for v in detail["comparator_confidently_wrong"].values()))

    def test_efficiency_is_not_claimed(self):
        """F pays for its retries. The gate says so instead of hiding it in a mean."""
        gate = _gates()["G6 intervention efficiency"]
        self.assertFalse(gate["pass"])
        self.assertGreater(gate["detail"]["F_minus_E_cost"], 0)


class RevisionTests(unittest.TestCase):
    def _registry(self):
        registry = revision84.ModelRegistry()
        registry.register("xor(x1,x2)", "simulated",
                          [(0, 0), (0, 1), (1, 0), (1, 1)], {"holdout_accuracy": 0.97})
        registry.revise({"cell": [1, 1], "observed": 1, "predicted": 0}, "and(x1,x2)",
                        [(0, 0), (0, 1), (1, 0), (1, 1)],
                        {"scope": [(1, 1)], "holdout_accuracy": 0.99})
        return registry

    def test_the_refuted_model_stays_in_the_record(self):
        registry = self._registry()
        state = registry.state()
        self.assertEqual(state[1]["status"], "downgraded")
        self.assertIn("counterexample", state[1]["reason"])
        self.assertEqual(state[2]["status"], "active")
        self.assertEqual(len(registry.versions), 2)

    def test_the_log_is_append_only_and_verifiable(self):
        registry = self._registry()
        self.assertTrue(registry.verify_log())
        self.assertEqual([e["kind"] for e in registry.log],
                         ["register", "downgrade", "narrow_scope", "register"])

    def test_a_simulation_cannot_be_relabelled_as_a_field_result(self):
        registry = self._registry()
        attempt = registry.promotion_attempt(1, "field")
        self.assertFalse(attempt["allowed"])
        self.assertEqual(attempt["current"], "simulated")


class VerdictTests(unittest.TestCase):
    def test_the_efficiency_failure_gets_its_own_state(self):
        verdict = machine.decide_alpha84(gates=gates84.run_gates()["gates"])
        self.assertEqual(verdict["state"],
                         "CAUSAL_DISCRIMINATION_ESTABLISHED_PAYOFF_UNCONFIRMED")
        # only the efficiency claim falls; the discrimination result still stands
        self.assertFalse(verdict["later_stages_may_not_be_cited"])

    def test_an_upstream_failure_blocks_everything(self):
        gates = [dict(g) for g in gates84.run_gates()["gates"]]
        gates[2]["pass"] = False
        verdict = machine.decide_alpha84(gates=gates)
        self.assertEqual(verdict["state"], "IDENTIFICATION_NOT_BETTER_THAN_CONTROL")

    def test_the_earlier_verdicts_are_carried_unchanged(self):
        inherited = gates84.run_gates()["inherited"]
        self.assertEqual(inherited["alpha.81_action_payoff"], "GAIN_NOT_CONFIRMED")
        self.assertIn("FAIL", inherited["alpha.83_payoff"])
        self.assertIn("not established", inherited["alpha.83_institutional_independence"])


class PreregistrationTests(unittest.TestCase):
    def test_the_registration_is_frozen_before_the_sweep(self):
        prereg = gates84.PREREGISTRATION
        self.assertEqual(prereg["min_effect"], 0.10)
        self.assertEqual(prereg["primary_comparison"], ["F", "E"])
        self.assertEqual(prereg["multiplicity"], "holm")
        self.assertEqual(len(prereg["seeds"]), 8)
        self.assertEqual(prereg["seeds"], sorted(set(prereg["seeds"])))

    def test_every_arm_is_named_with_its_rule(self):
        self.assertEqual(set(gates84.PREREGISTRATION["arm_definitions"]), set("ABCDEF"))


if __name__ == "__main__":
    unittest.main()