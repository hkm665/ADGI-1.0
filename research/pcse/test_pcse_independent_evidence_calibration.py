import unittest
from pcse_independent_evidence_calibration import IndependentEvidenceCalibrator


def make(min_samples=4):
    return IndependentEvidenceCalibrator(
        trusted_sources={"actuator_audit", "dynamics_holdout"},
        min_samples=min_samples)


def add(m, rid, target="execution_success", outcome=1, **kw):
    defaults = dict(event_time=len(m._records), source="actuator_audit",
                    partition="calibration", regime_id="default",
                    independently_verified=True, failure_domain="audit_store",
                    diagnosed_failure_domain="plant_controller",
                    leakage_group="train-A", label_status="final")
    defaults.update(kw)
    return m.add_record(record_id=rid, target=target, outcome=outcome, **defaults)


class IndependentEvidenceCalibrationTests(unittest.TestCase):
    def test_only_independent_trusted_calibration_records_update_posterior(self):
        m = make()
        for i in range(8):
            add(m, str(i), outcome=1)
        add(m, "bad-source", source="model_self_report")
        add(m, "shared-failure", failure_domain="plant_controller")
        add(m, "unverified", independently_verified=False)
        add(m, "pending", label_status="provisional")
        p = m.posterior("execution_success")
        self.assertEqual(p["sample_count"], 8)
        self.assertGreater(p["mean"], .8)
        self.assertEqual(len(m.diagnostics()["quarantined_records"]), 4)

    def test_validation_partition_is_scored_but_never_learns(self):
        m = make()
        for i in range(12):
            add(m, f"train-{i}", outcome=1 if i < 10 else 0)
        before = m.posterior("execution_success")
        row = add(m, "heldout", outcome=0, partition="validation",
                  leakage_group="heldout-B")
        after = m.posterior("execution_success")
        self.assertFalse(row["accepted"])
        self.assertTrue(row["scored"])
        self.assertEqual(before, after)
        score = m.score_validation("execution_success")
        self.assertEqual(score["count"], 1)
        self.assertGreater(score["brier"], .5)

    def test_regime_change_invalidates_old_calibration_without_deleting_it(self):
        m = make()
        for i in range(10):
            add(m, str(i), outcome=1)
        m.set_regime("execution_success", "post-change")
        p = m.posterior("execution_success")
        self.assertEqual(p["sample_count"], 0)
        self.assertFalse(p["decision_eligible"])
        self.assertEqual(len(m.diagnostics()["regime_history"]), 1)
        row = add(m, "stale", regime_id="default")
        self.assertIn("stale_regime", row["quarantine_reasons"])

    def test_small_sample_never_becomes_decision_eligible(self):
        m = make(min_samples=10)
        for i in range(9):
            add(m, str(i), outcome=1)
        p = m.posterior("execution_success")
        self.assertGreater(p["mean"], .8)
        self.assertFalse(p["calibrated"])
        self.assertFalse(p["decision_eligible"])

    def test_targets_are_separate(self):
        m = make()
        for i in range(8):
            add(m, f"e{i}", outcome=1)
            add(m, f"d{i}", target="dynamics_validity", outcome=0,
                source="dynamics_holdout")
        self.assertGreater(m.posterior("execution_success")["mean"], .8)
        self.assertLess(m.posterior("dynamics_validity")["mean"], .2)

    def test_duplicate_ids_and_invalid_targets_rejected(self):
        m = make()
        add(m, "one")
        with self.assertRaises(ValueError):
            add(m, "one")
        with self.assertRaises(ValueError):
            add(m, "two", target="sensor_health")


    def test_action_constraint_requires_both_independent_calibrators(self):
        m = make()
        for i in range(10):
            add(m, f"exec-{i}", outcome=1)
        self.assertFalse(m.effective_intervention()["decision_eligible"])
        for i in range(10):
            add(m, f"dyn-{i}", target="dynamics_validity", outcome=1,
                source="dynamics_holdout", leakage_group="dynamics-train")
        result = m.effective_intervention()
        self.assertTrue(result["decision_eligible"])
        self.assertGreater(result["effective_probability"], .8)
        self.assertEqual(len(result["conservative_interval_95"]), 2)


    def test_cross_partition_group_overlap_quarantines_both_arrival_orders(self):
        for validation_first in (False, True):
            m = make()
            calibration = dict(
                target="execution_success", event_time=1, outcome=1,
                source="actuator_audit", partition="calibration",
                regime_id="default", independently_verified=True,
                failure_domain="audit_store",
                diagnosed_failure_domain="plant_controller",
                leakage_group="same-physical-run", label_status="final")
            validation = dict(calibration)
            validation.update(record_id="validation", partition="validation", outcome=0)
            calibration["record_id"] = "calibration"
            if validation_first:
                m.add_record(**validation)
                m.add_record(**calibration)
            else:
                m.add_record(**calibration)
                m.add_record(**validation)
            self.assertEqual(m.posterior("execution_success")["sample_count"], 0)
            self.assertEqual(m.score_validation("execution_success")["count"], 0)
            self.assertEqual(len(m.diagnostics()["quarantined_records"]), 2)


if __name__ == "__main__":
    unittest.main()
