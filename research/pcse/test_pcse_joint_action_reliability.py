import unittest
from pcse_joint_action_reliability import JointActionReliabilityCalibrator


def make(min_pairs=4):
    return JointActionReliabilityCalibrator(
        trusted_execution_sources={"actuator_audit"},
        trusted_dynamics_sources={"dynamics_lab"},
        min_pairs=min_pairs)


def add(m, pair_id, e, d, **kw):
    args = dict(
        pair_id=pair_id, event_time=len(m._pairs),
        execution_success=e, dynamics_valid=d,
        execution_source="actuator_audit", dynamics_source="dynamics_lab",
        execution_evidence_domain="actuator_audit_store",
        dynamics_evidence_domain="dynamics_validation_lab",
        diagnosed_execution_failure_domain="plant_controller",
        diagnosed_dynamics_failure_domain="physics_model",
        execution_independently_verified=True,
        dynamics_independently_verified=True,
        partition="calibration", regime_id="default",
        leakage_group="calibration-only", label_status="final")
    args.update(kw)
    return m.add_pair(**args)


class JointActionReliabilityTests(unittest.TestCase):
    def test_positive_dependence_is_not_replaced_by_marginal_product(self):
        m = make(min_pairs=10)
        for i in range(90):
            add(m, f"both-{i}", 1, 1)
        for i in range(10):
            add(m, f"neither-{i}", 0, 0)
        p = m.posterior()
        self.assertTrue(p["decision_eligible"])
        self.assertGreater(p["joint_success_probability"],
                           p["independence_product"] + .05)
        self.assertGreater(p["dependence_correlation"], .5)
        self.assertAlmostEqual(p["effective_intervention_probability"],
                               p["joint_success_probability"])

    def test_negative_dependence_can_make_product_overestimate_joint(self):
        m = make(min_pairs=10)
        for i in range(50):
            add(m, f"e-only-{i}", 1, 0)
        for i in range(50):
            add(m, f"d-only-{i}", 0, 1)
        p = m.posterior()
        self.assertLess(p["joint_success_probability"],
                        p["independence_product"] - .1)
        self.assertLess(p["dependence_correlation"], -.8)

    def test_independent_pattern_matches_factorization_approximately(self):
        m = make(min_pairs=10)
        for i in range(81):
            add(m, f"11-{i}", 1, 1)
        for i in range(9):
            add(m, f"10-{i}", 1, 0)
        for i in range(9):
            add(m, f"01-{i}", 0, 1)
        for i in range(1):
            add(m, f"00-{i}", 0, 0)
        p = m.posterior()
        self.assertLess(abs(p["dependence_delta"]), .02)

    def test_no_paired_evidence_means_no_action_probability(self):
        m = make(min_pairs=10)
        self.assertFalse(m.posterior()["decision_eligible"])
        self.assertIsNone(m.posterior()["effective_intervention_probability"])

    def test_shared_source_or_measurement_domain_is_quarantined(self):
        m = make()
        add(m, "shared-source", 1, 1, dynamics_source="actuator_audit")
        add(m, "shared-domain", 1, 1, dynamics_evidence_domain="actuator_audit_store")
        self.assertEqual(m.posterior()["sample_count"], 0)
        self.assertEqual(len(m.diagnostics()["quarantined_pairs"]), 2)

    def test_cross_partition_group_overlap_quarantines_both_orders(self):
        for validation_first in (False, True):
            m = make()
            base = dict(
                pair_id="calibration", event_time=1, execution_success=1,
                dynamics_valid=1, execution_source="actuator_audit",
                dynamics_source="dynamics_lab",
                execution_evidence_domain="actuator_audit_store",
                dynamics_evidence_domain="dynamics_validation_lab",
                diagnosed_execution_failure_domain="plant_controller",
                diagnosed_dynamics_failure_domain="physics_model",
                execution_independently_verified=True,
                dynamics_independently_verified=True,
                regime_id="default", leakage_group="same-run",
                label_status="final")
            calibration = dict(base, partition="calibration")
            validation = dict(base, pair_id="validation", partition="validation")
            if validation_first:
                m.add_pair(**validation)
                m.add_pair(**calibration)
            else:
                m.add_pair(**calibration)
                m.add_pair(**validation)
            self.assertEqual(m.posterior()["sample_count"], 0)
            self.assertEqual(m.score_validation()["count"], 0)
            self.assertEqual(len(m.diagnostics()["quarantined_pairs"]), 2)

    def test_validation_is_scored_but_never_updates_joint_posterior(self):
        m = make(min_pairs=2)
        add(m, "c1", 1, 1)
        add(m, "c2", 1, 1)
        before = m.posterior()
        add(m, "v1", 0, 0, partition="validation",
            leakage_group="heldout-only")
        after = m.posterior()
        self.assertEqual(before["sample_count"], after["sample_count"])
        self.assertEqual(before["category_counts"], after["category_counts"])
        self.assertEqual(m.score_validation()["count"], 1)

    def test_regime_change_resets_active_joint_evidence(self):
        m = make(min_pairs=2)
        add(m, "old1", 1, 1)
        add(m, "old2", 1, 1)
        m.set_regime("new")
        self.assertEqual(m.posterior()["sample_count"], 0)
        self.assertFalse(m.posterior()["decision_eligible"])
        self.assertEqual(len(m.diagnostics()["regime_history"]), 1)


if __name__ == "__main__":
    unittest.main()
