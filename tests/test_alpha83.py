"""Tests for alpha.83: autonomous discovery, L4 mechanisms, transfer, intervention, prior audit."""
from __future__ import annotations

import functools
import unittest

from adgi.acs import (discovery83, gates83, generators83, intervention83, invariance83, machine,
                      prior_audit83)


@functools.lru_cache(maxsize=1)
def _gates():
    return {g["name"]: g for g in gates83.run_gates()}


class GeneratorTests(unittest.TestCase):
    def test_development_mechanisms_all_carry_the_same_relation(self):
        for name, builder in generators83.DEVELOPMENT_MECHANISMS.items():
            rows = builder(7, 400)
            acc = sum(1 for r in rows if (r.x1 ^ r.x2) == r.y) / len(rows)
            self.assertGreater(acc, 0.90, msg=name)

    def test_supports_differ_so_a_lookup_cannot_transfer(self):
        supports = generators83.supports()
        self.assertEqual(len(supports["state_transition"]), 3)
        self.assertEqual(len(supports["independent_program"]), 3)
        self.assertNotEqual(set(supports["state_transition"]),
                            set(supports["independent_program"]))

    def test_surface_twin_looks_the_same_and_behaves_differently(self):
        twin = generators83.surface_twin(3, 400)
        reference = generators83.explicit_rule(3, 400)
        and_acc = sum(1 for r in twin if (r.x1 & r.x2) == r.y) / len(twin)
        xor_acc = sum(1 for r in reference if (r.x1 ^ r.x2) == r.y) / len(reference)
        self.assertGreater(and_acc, 0.90)
        self.assertGreater(xor_acc, 0.90)
        self.assertEqual({(r.x1, r.x2) for r in twin}, {(r.x1, r.x2) for r in reference})

    def test_confounded_decoy_predicts_without_causing(self):
        rows = generators83.confounded(11, 500)
        self.assertGreater(sum(1 for r in rows if r.z == r.y) / len(rows), 0.85)

    def test_mechanism_independence_is_about_code_paths(self):
        audit = generators83.independence_audit()
        self.assertTrue(audit["distinct_implementations"])
        self.assertEqual(audit["identical_bodies"], [])


class DiscoveryTests(unittest.TestCase):
    def test_candidate_space_is_built_not_looked_up(self):
        pool = discovery83.build_candidates()
        self.assertGreater(len(pool), 100)
        self.assertIn("xor(x1, x2)", {e.render() for e in pool})
        self.assertTrue(any("z" in e.render() for e in pool))

    def test_the_relation_is_not_privileged(self):
        pool = discovery83.build_candidates()
        depth2 = [e for e in pool if e.depth >= 2]
        self.assertGreater(len(depth2), 20)

    def test_clean_data_all_reasonable_arms_find_it(self):
        train = generators83.explicit_rule(101, 300)
        validation = generators83.explicit_rule(601, 150)
        for arm in ("B", "C", "D", "E", "F"):
            found = discovery83.discover(train, validation, arm=arm, seed=101)
            self.assertIsNotNone(found.expression, msg=arm)
            self.assertGreater(found.validation_accuracy, 0.85, msg=arm)

    def test_polarity_is_paid_for_so_a_conjunction_is_not_reported_inside_out(self):
        rows = generators83.surface_twin(151, 300)
        found = discovery83.discover(rows, rows, arm="F")
        self.assertIsNotNone(found.expression)
        self.assertGreater(found.validation_accuracy, 0.90)

    def test_pure_noise_makes_the_autonomous_arm_abstain(self):
        import random

        rng = random.Random(5)
        rows = [generators83.Row(f"n{i}", rng.randint(0, 1), rng.randint(0, 1),
                                 rng.randint(0, 1), rng.randint(0, 1), "noise")
                for i in range(200)]
        found = discovery83.discover(rows, rows, arm="F")
        self.assertTrue(found.abstained)

    def test_same_seed_same_structure(self):
        train = generators83.explicit_rule(102, 200)
        a = discovery83.discover(train, train, arm="F", seed=102)
        b = discovery83.discover(train, train, arm="F", seed=102)
        self.assertEqual(a.expression.render(), b.expression.render())


class TransferTests(unittest.TestCase):
    def _frozen(self):
        train = generators83.explicit_rule(101, 300)
        return discovery83.discover(train, train, arm="F", seed=101)

    def test_full_support_mechanisms_are_invariant(self):
        frozen = self._frozen()
        transfer = invariance83.transfer_all(frozen, {
            "compositional": generators83.compositional(111, 300),
            "withheld_random": generators83.withheld_random(141, 300)})
        self.assertEqual(sorted(transfer["invariant"]), ["compositional", "withheld_random"])

    def test_missing_corner_is_underdetermined_not_invariant(self):
        frozen = self._frozen()
        transfer = invariance83.transfer_all(frozen, {
            "state_transition": generators83.state_transition(121, 300)})
        self.assertEqual(transfer["underdetermined"], ["state_transition"])

    def test_changed_relation_is_detected(self):
        frozen = self._frozen()
        transfer = invariance83.transfer_all(frozen, {
            "surface_twin": generators83.surface_twin(151, 300)})
        check = invariance83.false_invariance_check(transfer, "surface_twin")
        self.assertFalse(check["false_invariance"])
        self.assertEqual(check["status"], "failed")

    def test_revision_changes_the_structure_and_keeps_the_trace(self):
        frozen = self._frozen()
        record = invariance83.revise(frozen, "surface_twin", generators83.surface_twin(151, 300))
        self.assertTrue(record["changed"])
        self.assertEqual(len(record["trace"]), 3)
        self.assertGreater(record["recovered"], 0.90)


class InterventionTests(unittest.TestCase):
    def test_do_z_collapses_the_decoy_and_leaves_the_relation_alone(self):
        suite = intervention83.run_suite(101)
        contrast = suite["contrast"]
        self.assertGreater(contrast["decoy"]["observational"] - contrast["decoy"]["do_z"], 0.20)
        self.assertLess(abs(contrast["relation"]["do_z"] - contrast["relation"]["observational"]),
                        0.10)
        self.assertIn("association", contrast["verdict"])

    def test_intervention_is_scoped_to_its_conditions(self):
        suite = intervention83.run_suite(101)
        self.assertIn("reading", suite["contrast"])


class PriorAuditTests(unittest.TestCase):
    def test_discoverer_cannot_see_the_generators(self):
        audit = prior_audit83.run((101, 102), (901,))
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["static"]["forbidden_imports"], [])
        self.assertFalse(audit["runtime"]["generators_module_present_in_discoverer"])

    def test_author_independence_is_not_claimed(self):
        self.assertFalse(prior_audit83.run((101,), (901,))["author_independence"])

    def test_overlapping_seeds_are_refused(self):
        overlapping = prior_audit83.seed_disjoint((101, 102), (102, 901))
        self.assertFalse(overlapping["passed"])
        self.assertEqual(overlapping["overlap"], [102])


class GateTests(unittest.TestCase):
    def test_five_of_six_gates_pass_and_payoff_does_not(self):
        gates = _gates()
        for name in ("G1_identity_constraint", "G2_autonomous_generation", "G3_heldout_prediction",
                     "G4_cross_generator_invariance", "G5_counterexample_revision"):
            self.assertTrue(gates[name]["passed"], msg=name)
        self.assertFalse(gates["G6_selection_payoff"]["passed"])

    def test_heldout_gate_uses_a_bootstrap_bound(self):
        gate = _gates()["G3_heldout_prediction"]
        self.assertGreater(gate["lcb_difference"], 0)
        self.assertIn("per_seed", gate)

    def test_payoff_gate_is_holm_adjusted(self):
        gate = _gates()["G6_selection_payoff"]
        thresholds = [c["threshold"] for c in gate["contrasts"]]
        self.assertEqual(thresholds, sorted(thresholds))
        self.assertEqual(gate["delta"], 0.10)

    def test_registration_is_fixed(self):
        reg = gates83.PREREGISTRATION
        self.assertEqual(reg["delta"], 0.10)
        self.assertEqual(reg["primary_contrast"], "F_vs_E")
        self.assertEqual(len(reg["seeds"]), 8)
        self.assertEqual(set(reg["seeds"]) & set(reg["blind_seeds"]), set())


class MachineTests(unittest.TestCase):
    def _gates_with(self, failing: str | None = None):
        names = ["G1_identity_constraint", "G2_autonomous_generation", "G3_heldout_prediction",
                 "G4_cross_generator_invariance", "G5_counterexample_revision",
                 "G6_selection_payoff"]
        return [{"name": n, "passed": n != failing} for n in names]

    def test_each_gate_has_its_own_failure_state(self):
        mapping = {"G1_identity_constraint": "IDENTITY_UNVERIFIED",
                   "G2_autonomous_generation": "DISCOVERY_NOT_REPRODUCIBLE",
                   "G3_heldout_prediction": "PREDICTION_FAILED",
                   "G4_cross_generator_invariance": "INVARIANCE_NOT_ESTABLISHED",
                   "G5_counterexample_revision": "REVISION_FAILED",
                   "G6_selection_payoff": "AUTONOMOUS_DISCOVERY_ESTABLISHED_PAYOFF_UNCONFIRMED"}
        for gate, state in mapping.items():
            result = machine.decide_alpha83(gates=self._gates_with(gate))
            self.assertEqual(result["state"], state, msg=gate)

    def test_a_payoff_failure_does_not_erase_the_discovery_result(self):
        result = machine.decide_alpha83(gates=self._gates_with("G6_selection_payoff"))
        self.assertFalse(result["later_stages_may_not_be_cited"])
        self.assertIn("payoff", result["scope"])

    def test_missing_gate_blocks(self):
        result = machine.decide_alpha83(gates=self._gates_with()[:-1])
        self.assertEqual(result["state"], "BLOCKED")

    def test_all_passing_is_the_only_full_state(self):
        self.assertEqual(machine.decide_alpha83(gates=self._gates_with())["state"],
                         "AUTONOMOUS_DISCOVERY_ESTABLISHED")


if __name__ == "__main__":
    unittest.main()