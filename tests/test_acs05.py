"""Tests for ACS 0.5: the raw-data entry, the two-part code, the four gates, and the rule that a
controller without a consequence model may not be described as one that has one."""
from __future__ import annotations

import unittest

from adgi.acs import calibration, gates, loop, machine, structure
from adgi.acs.rawdata import AggregatedData, Dataset, Observation, aggregate, require_identity


class RawEntryTests(unittest.TestCase):
    def test_aggregated_input_is_refused(self):
        with self.assertRaises(AggregatedData):
            require_identity([(("a"), 1, 2)])
        with self.assertRaises(AggregatedData):
            from adgi.acs.rawdata import from_rows
            from_rows([{"frame": 0, "subject": 0, "y": 1}], capacity=20)

    def test_rows_with_identity_are_accepted(self):
        from adgi.acs.rawdata import from_rows
        dataset = from_rows([{"frame": 0, "subject": 0, "y": 1, "object": 3}])
        self.assertEqual(dataset.distinct_instances(), 1)
        self.assertEqual(dataset.repeats(), 0)

    def test_aggregate_destroys_exactly_what_matters(self):
        a, b = structure.synthetic_pair()
        self.assertEqual(aggregate(a), aggregate(b))          # the lossy view is identical
        self.assertNotEqual(structure.compression_bits(a), structure.compression_bits(b))


class CodeLengthTests(unittest.TestCase):
    def test_identical_counts_different_identity_separate(self):
        a, b = structure.synthetic_pair()
        self.assertEqual(a.cell_label_counts(), b.cell_label_counts())
        self.assertGreater(structure.compression_bits(a) - structure.compression_bits(b), 0.5)

    def test_the_winner_is_a_different_structure(self):
        a, b = structure.synthetic_pair()
        self.assertNotEqual(structure.best_structure(a)["best"]["kind"],
                            structure.best_structure(b)["best"]["kind"])

    def test_local_split_is_offered_and_can_win(self):
        rows = [Observation(i, (0, 0), 1, i, (i % 2,)) for i in range(4)]
        rows += [Observation(10 + j, (1, 1), j % 2, 4 + j, (j % 2,)) for j in range(8)]
        dataset = Dataset(rows)
        best = structure.best_structure(dataset)["best"]
        self.assertTrue(best["uses_parity"])
        # which form wins is data-dependent -- global parity or parity in one cell -- but only the
        # cell that pays may be split, and here that is (1, 1)
        self.assertEqual(len(loop.units_from_dataset(dataset)), 5)

    def test_merging_upstream_looks_like_compression(self):
        # This is the hazard the identity guard exists for: if two distinct objects are collapsed
        # into one id before the encoder sees them, the code gets shorter and the saving is an
        # artefact of the lost identity, not evidence of structure.
        a, _ = structure.synthetic_pair()
        merged = Dataset([Observation(0, o.cell, o.label, o.step, o.attrs) for o in a.observations],
                         a.instance_capacity)
        self.assertLess(structure.compression_bits(merged), structure.compression_bits(a))
        self.assertEqual(merged.distinct_instances(), 1)


class LoopTests(unittest.TestCase):
    def test_cells_are_split_only_when_they_pay(self):
        # the diagonal with no parity effect: splitting any cell buys nothing, so nothing splits
        rows = []
        for step, cell in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)] * 3):
            rows.append(Observation(step % 6, cell, int(cell[0] == cell[1]), step, (step % 2,)))
        self.assertEqual(len(loop.units_from_dataset(Dataset(rows))), 4)

    def test_evidence_alone_cannot_pass_the_ceiling(self):
        self.assertAlmostEqual(loop.run_loop("C", seed=11)["utility"],
                               loop.run_loop("A", seed=11)["utility"], places=6)

    def test_structure_alone_cannot_start(self):
        self.assertEqual(loop.run_loop("B", seed=11)["units"], 4)

    def test_the_trigger_policy_uses_both_actions(self):
        run = loop.run_loop("D", seed=11)
        actions = {s["action"] for s in run["steps"]}
        self.assertIn("query", actions)
        self.assertGreater(run["units"], 4)

    def test_random_control_is_cost_matched(self):
        comparison = loop.comparison(seeds=(11, 23))
        self.assertEqual(comparison["cost"]["D"], comparison["cost"]["R"])


class GateTests(unittest.TestCase):
    def test_bootstrap_bound_is_below_the_mean(self):
        stats = gates.bootstrap_lcb([0.0, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125])
        self.assertLess(stats["lcb"], stats["mean"])

    def test_fidelity_gate_passes_on_the_constructed_pair(self):
        self.assertTrue(gates.fidelity_gate()["passed"])

    def test_validity_gate_uses_a_frozen_structure(self):
        report = gates.structure_validity_gate()
        self.assertTrue(report["passed"])
        self.assertGreater(report["holdout_gain_bits"], 0)

    def test_payoff_gate_refuses_a_bound_below_delta(self):
        comparison = {"utility": {"A": 0.875, "B": 0.875, "C": 0.875, "D": 0.95,
                                  "E": 0.875, "F": 0.875, "R": 0.875},
                      "cost": {"D": 10, "R": 10},
                      "per_seed": {"A": [0.875] * 7, "B": [0.875] * 7, "C": [0.875] * 7,
                                   "D": [0.875, 0.875, 0.875, 0.875, 0.875, 1.0, 0.875]}}
        report = gates.payoff_gate(comparison, delta=0.05)
        self.assertFalse(report["passed"])
        self.assertFalse(report["lcb_exceeds_delta"])


class CalibrationTests(unittest.TestCase):
    def test_a_constant_predictor_does_not_count_as_calibration(self):
        pairs = [(0.2, 0.0)] * 20 + [(0.3, 0.0)] * 10 + [(0.1, 0.125)]
        report = calibration.calibrate(pairs)
        self.assertTrue(report["collapsed_to_constant"])
        self.assertFalse(report["beats_constant_auc"])
        self.assertFalse(report["passed"])

    def test_consequence_loop_records_the_chain(self):
        report = calibration.consequence_loop([(0.5, 0.0), (0.5, 1.0), (0.5, 0.0)])
        self.assertEqual(len(report["history"]), 3)
        self.assertIn("slope_after", report["history"][0])


class MachineTests(unittest.TestCase):
    def _gates(self, **overrides):
        base = [{"name": "G1_information_fidelity", "passed": True},
                {"name": "G2_structure_validity", "passed": True},
                {"name": "G3_process_distinction", "passed": True},
                {"name": "G4_action_payoff", "passed": True, "lcb_exceeds_delta": True,
                 "differences": {"beats_random": 0.08}, "gamma": {"lcb": 0.06}}]
        for gate in base:
            gate.update(overrides.get(gate["name"].split("_")[0], {}))
        return base

    def test_unfaithful_input_blocks(self):
        result = machine.decide_acs05(gates=self._gates(G1={"passed": False}),
                                      replication_passed=None)
        self.assertEqual(result["state"], "BLOCKED")
        self.assertTrue(result["later_stages_may_not_be_cited"])

    def test_invalid_structure_is_not_a_mechanism(self):
        result = machine.decide_acs05(gates=self._gates(G2={"passed": False}),
                                      replication_passed=None)
        self.assertEqual(result["state"], "MECHANISM_UNRESOLVED")

    def test_indistinguishable_processes_have_their_own_state(self):
        result = machine.decide_acs05(gates=self._gates(G3={"passed": False}),
                                      replication_passed=None)
        self.assertEqual(result["state"], "PROCESS_SEPARATION_FAILED")

    def test_bound_below_delta_is_directional_only(self):
        result = machine.decide_acs05(
            gates=self._gates(G4={"passed": False, "lcb_exceeds_delta": False}),
            replication_passed=None)
        self.assertEqual(result["state"], "GAIN_NOT_CONFIRMED")
        self.assertTrue(result["later_stages_may_not_be_cited"])

    def test_zero_difference_is_no_gain(self):
        result = machine.decide_acs05(
            gates=self._gates(G4={"passed": False, "lcb_exceeds_delta": False,
                                  "differences": {"beats_random": 0.0}}),
            replication_passed=None)
        self.assertEqual(result["state"], "NO_DEMONSTRATED_GAIN")

    def test_unrun_replication_is_not_a_pass(self):
        result = machine.decide_acs05(gates=self._gates(), replication_passed=None)
        self.assertEqual(result["state"], "NOT_REPLICATED")


if __name__ == "__main__":
    unittest.main()