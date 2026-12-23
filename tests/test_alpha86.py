"""alpha.86: autonomous variable discovery must be sound before it is useful."""
from __future__ import annotations

import unittest

from adgi.acs import discover86, engine86, evidence86, gates86, machine


class EvidenceChainTests(unittest.TestCase):
    def test_acknowledgement_without_a_witness_is_not_evidence(self):
        ack = evidence86.Acknowledgement("a1", True, "ack")
        record = evidence86.stage(True, ack, None)
        self.assertEqual(record["stage"], evidence86.ACKNOWLEDGED)
        self.assertFalse(record["usable_as_intervention"])

    def test_witness_upgrades_the_stage(self):
        rows = [engine86.Row(0, 1, 0, 0) for _ in range(40)]
        ack = evidence86.Acknowledgement("a1", True, "ack")
        record = evidence86.stage(True, ack, evidence86.witness("a1", "x1", 0, rows))
        self.assertEqual(record["stage"], evidence86.EFFECT_OBSERVED)
        self.assertTrue(record["usable_as_intervention"])

    def test_naive_chain_accepts_the_forgery(self):
        ack = evidence86.Acknowledgement("a1", True, "ack")
        self.assertTrue(evidence86.naive_stage(ack)["usable_as_intervention"])
        lying = [engine86.Row(1, 0, 0, 0) for _ in range(40)]  # the treatment never landed
        record = evidence86.stage(True, ack, evidence86.witness("a1", "x1", 0, lying))
        self.assertEqual(record["stage"], evidence86.ACKNOWLEDGED)
        self.assertFalse(record["usable_as_intervention"])

    def test_partial_application_is_not_evidence(self):
        ack = evidence86.Acknowledgement("a1", True, "ack")
        half = [engine86.Row(1, 0, 0, 0) for _ in range(20)] + \
               [engine86.Row(0, 0, 0, 0) for _ in range(20)]
        record = evidence86.stage(True, ack, evidence86.witness("a1", "x1", 1, half))
        self.assertFalse(record["usable_as_intervention"])

    def test_no_request_means_nothing_happened(self):
        record = evidence86.stage(False, None, None)
        self.assertIsNone(record["stage"])


def _batches(task, seed):
    """The two-sided batches the engine itself would execute, for tests that look inside."""
    out = {}
    for variable in ("x1", "x2"):
        pair = {}
        for value in (0, 1):
            result = engine86.run_do(task, variable, value, seed + 11 + value)
            if result["stage"]["usable_as_intervention"]:
                pair[str(value)] = result["rows"]
        if len(pair) == 2:
            out[variable] = pair
    return out


class DiscoveryTests(unittest.TestCase):
    def test_no_evidence_produces_no_claim(self):
        task = engine86.TASKS["hidden_direct"]
        out = discover86.discover(engine86.observe(task, 101), {}, ("x1", "x2"))
        self.assertEqual(out["status"], "no_evidence")
        self.assertIsNone(out["proposal"])

    def test_gap_detected_on_hidden_direct(self):
        task = engine86.TASKS["hidden_direct"]
        gaps = discover86.gap(engine86.observe(task, 101), _batches(task, 101))
        self.assertTrue(gaps["x1"]["confounded"])
        self.assertFalse(gaps["x2"]["confounded"])

    def test_no_gap_without_a_hidden_cause(self):
        task = engine86.TASKS["no_hidden"]
        gaps = discover86.gap(engine86.observe(task, 101), _batches(task, 101))
        self.assertFalse(any(g["confounded"] for g in gaps.values()))

    def test_coupling_set_is_discovered_not_assumed(self):
        task = engine86.TASKS["hidden_via_mediator"]
        out = discover86.discover(engine86.observe(task, 101), _batches(task, 101),
                                  ("x1", "x2"))
        self.assertEqual(out["status"], "proposed")
        self.assertEqual(sorted(out["proposal"]["parents"]), ["x1", "x2"])
        self.assertEqual(out["proposal"]["classes"], 2)
        self.assertGreaterEqual(len(out["derivation"]), 3)

    def test_cardinality_needs_evidence(self):
        task = engine86.TASKS["no_hidden"]
        out = discover86.discover(engine86.observe(task, 101), _batches(task, 101),
                                  ("x1", "x2"))
        self.assertIsNone(out["proposal"])


class EngineTests(unittest.TestCase):
    def test_template_arm_fails_the_second_coupling_shape(self):
        self.assertEqual(engine86.run_task("hidden_via_mediator", "T", 101)["outcome"], "wrong")
        self.assertEqual(engine86.run_task("hidden_via_mediator", "F86", 101)["outcome"],
                         "correct")

    def test_forged_executor_leaves_only_refusal(self):
        for arm in engine86.ARMS:
            row = engine86.run_task("forged_ack", arm, 101)
            self.assertEqual(row["outcome"], "wrong" if arm != "F86" else "abstain")

    def test_underpowered_task_is_refused(self):
        self.assertEqual(engine86.run_task("underpowered", "F86", 101)["outcome"], "abstain")
        self.assertEqual(engine86.run_task("underpowered", "T", 101)["outcome"], "wrong")

    def test_scoring_ignores_extra_claim_fields(self):
        row = engine86.run_task("hidden_direct", "F86", 101)
        self.assertIn("derived_from", row["claim"])
        self.assertEqual(row["outcome"], "correct")

    def test_no_structural_false_claim_across_seeds(self):
        for seed in (101, 202, 303):
            for task in ("hidden_direct", "hidden_via_mediator"):
                row = engine86.run_task(task, "F86", seed)
                self.assertNotEqual(row["outcome"], "wrong", f"{task}@{seed}")


class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = gates86.run_gates()

    def _gates(self, overrides):
        gates = [dict(g) for g in self.result["gates"]]
        for gate in gates:
            if gate["gate"] in overrides:
                gate["pass"] = overrides[gate["gate"]]
        return gates

    def test_six_gates_in_order(self):
        names = [g["gate"] for g in self.result["gates"]]
        self.assertEqual(len(names), 6)
        self.assertTrue(names[0].startswith("G1"))
        self.assertTrue(names[-1].startswith("G6"))

    def test_soundness_gates_pass(self):
        by = {g["gate"]: g["pass"] for g in self.result["gates"]}
        self.assertTrue(by["G1 four-stage evidence"])
        self.assertTrue(by["G4 fresh-batch verification and refusal"])
        self.assertTrue(by["G5 cognitive revision"])

    def test_utility_gate_passes_and_absolute_value_is_positive(self):
        gate = self.result["gates"][-1]
        self.assertTrue(gate["pass"])
        self.assertGreater(gate["detail"]["mean_utility"]["F86"], 0)

    def test_no_arm_beats_the_discovery_arm(self):
        utilities = self.result["gates"][-1]["detail"]["mean_utility"]
        self.assertEqual(max(utilities, key=utilities.get), "F86")

    def test_verdict_does_not_overclaim(self):
        verdict = machine.decide_alpha86(gates=self.result["gates"],
                                         robustness=self.result["robustness"])
        self.assertEqual(verdict["state"], "VARIABLE_DISCOVERY_PARTIAL")
        self.assertTrue(verdict["later_stages_may_not_be_cited"])

    def test_verdict_withholds_support_if_utility_fails(self):
        gates = self._gates({"G2 variable-gap detection": True,
                             "G3 construction without a template": True,
                             "G6 overall decision utility": False})
        verdict = machine.decide_alpha86(gates=gates, robustness=self.result["robustness"])
        self.assertEqual(verdict["state"], "VARIABLE_DISCOVERY_ESTABLISHED_PAYOFF_UNCONFIRMED")

    def test_power_failure_is_reported_as_partial_not_blocked(self):
        verdict = machine.decide_alpha86(gates=self.result["gates"],
                                         robustness=self.result["robustness"])
        self.assertIn("refusal", verdict["reason"])

    def test_verdict_blocks_on_soundness_failure(self):
        gates = self._gates({"G1 four-stage evidence": False})
        verdict = machine.decide_alpha86(gates=gates, robustness=self.result["robustness"])
        self.assertEqual(verdict["state"], "EVIDENCE_CHAIN_STILL_CONFLATES_ACK_AND_APPLY")

    def test_verdict_refuses_an_unstable_advantage(self):
        gates = self._gates({"G2 variable-gap detection": True,
                             "G3 construction without a template": True})
        verdict = machine.decide_alpha86(gates=gates,
                                         robustness={"cost_weight": False,
                                                     "abstain_penalty": False})
        self.assertEqual(verdict["state"], "UTILITY_IS_A_WEIGHT_CHOICE")

    def test_preregistration_is_frozen(self):
        pre = gates86.PREREGISTRATION
        self.assertEqual(pre["min_effect"], 0.10)
        self.assertEqual(pre["multiplicity"], "holm")
        self.assertEqual(len(pre["seeds"]), 8)
        self.assertEqual(pre["primary_comparison"], ["F86", "A85"])
        self.assertEqual(pre["utility"]["lambda_cost"], 0.15)

    def test_totals_reconcile_against_row_records(self):
        rows = self.result["rows"]
        seeds = len(gates86.PREREGISTRATION["seeds"])
        expected = seeds * len(engine86.TASKS) * len(engine86.ARMS)
        self.assertEqual(len(rows), expected)
        for arm in engine86.ARMS:
            subset = [r for r in rows if r["arm"] == arm]
            self.assertEqual(len(subset), seeds * len(engine86.TASKS))
            outcomes = [r["outcome"] for r in subset]
            self.assertEqual(len(outcomes), seeds * len(engine86.TASKS))
            self.assertTrue(all(o in ("correct", "wrong", "abstain") for o in outcomes))

    def test_reported_utility_recomputes_from_rows(self):
        rows = self.result["rows"]
        for arm in engine86.ARMS:
            subset = [r for r in rows if r["arm"] == arm]
            direct = 0.0
            for r in subset:
                w = gates86.RISK.get(r["task"], 1.0)
                direct += w * (1 if r["outcome"] == "correct" else
                               -1 if r["outcome"] == "wrong" else 0)
                direct -= 0.15 * r["cost"]["total"]
            self.assertAlmostEqual(direct / len(subset), gates86.utility(subset), places=9)

    def test_abstentions_are_mostly_mandatory(self):
        """Sixteen of seventeen F86 abstentions are the two refusal-only tasks."""
        rows = [r for r in self.result["rows"] if r["arm"] == "F86"]
        abstains = [r for r in rows if r["outcome"] == "abstain"]
        mandatory = [r for r in abstains
                     if engine86.TASKS[r["task"]].only_refusal]
        self.assertEqual(len(abstains), 17)
        self.assertEqual(len(mandatory), 16)

    def test_witness_does_not_claim_attribution(self):
        """The witness certifies a distribution, not a cause; the module must say so."""
        doc = (evidence86.EffectWitness.__doc__ or "").lower()
        self.assertIn("does **not** certify", doc)
        self.assertIn("causally_attributed".lower(), doc)

    def test_inherited_failures_are_preserved(self):
        inherited = self.result["inherited"]
        self.assertEqual(inherited["alpha.83_payoff"], "FAIL, not reopened")
        self.assertEqual(inherited["alpha.84_efficiency"], "FAIL, not reopened")
        self.assertFalse(inherited["alpha.84_polarity"]["polarity_identifiable"])


if __name__ == "__main__":
    unittest.main()