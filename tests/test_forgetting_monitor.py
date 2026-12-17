import unittest

from adgi.native_fingerprints import canonical_sha256
from adgi.forgetting_monitor import (
    build_forgetting_protocol,
    evaluate_forgetting_sentinels,
    validate_forgetting_protocol,
)


class ForgettingMonitorTests(unittest.TestCase):
    def setUp(self):
        self.protocol = build_forgetting_protocol(
            "a" * 64,
            {
                "old_reasoning": {
                    "role": "retained", "weight": 2.0,
                    "minimum_score": 0.70, "max_regression": 0.08,
                },
                "old_code": {
                    "role": "retained", "weight": 1.0,
                    "minimum_score": 0.65,
                },
                "new_domain": {"role": "new", "weight": 1.0},
                "new_language": {"role": "new", "weight": 3.0},
            },
            penalty_lambda=2.0,
            min_net_gain=0.01,
            max_no_train_drift=0.02,
        )
        self.parent = {
            "old_reasoning": 0.80, "old_code": 0.75,
            "new_domain": 0.30, "new_language": 0.40,
        }
        self.control = dict(self.parent)

    def test_candidate_eligible_only_after_no_train_and_retention_gates(self):
        candidate = {
            "old_reasoning": 0.78, "old_code": 0.74,
            "new_domain": 0.50, "new_language": 0.60,
        }
        result = evaluate_forgetting_sentinels(
            self.protocol, parent_scores=self.parent,
            no_train_scores=self.control, candidate_scores=candidate,
        )
        self.assertTrue(result["no_train_control"]["valid"])
        self.assertTrue(result["promotion_eligible"])
        self.assertAlmostEqual(result["new_task_weighted_gain"], 0.2)
        self.assertAlmostEqual(result["retained_task_weighted_regression"], 0.05 / 3.0)
        self.assertAlmostEqual(result["net_gain"], 0.2 - 2.0 * (0.05 / 3.0))
        self.assertEqual(result["decision"], "ELIGIBLE_FOR_SEPARATE_PROMOTION_REVIEW")

    def test_hard_floor_cannot_be_compensated_by_new_task_gain(self):
        candidate = {
            "old_reasoning": 0.69, "old_code": 0.74,
            "new_domain": 0.99, "new_language": 0.99,
        }
        result = evaluate_forgetting_sentinels(
            self.protocol, parent_scores=self.parent,
            no_train_scores=self.control, candidate_scores=candidate,
        )
        self.assertFalse(result["promotion_eligible"])
        self.assertEqual(result["hard_floor_violations"][0]["task_id"], "old_reasoning")

    def test_no_train_drift_invalidates_adjudication(self):
        control = dict(self.parent)
        control["old_code"] = 0.80
        result = evaluate_forgetting_sentinels(
            self.protocol, parent_scores=self.parent,
            no_train_scores=control, candidate_scores=control,
        )
        self.assertFalse(result["no_train_control"]["valid"])
        self.assertFalse(result["promotion_eligible"])

    def test_protocol_tampering_is_rejected(self):
        changed = dict(self.protocol)
        changed["penalty_lambda"] = 0.0
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            validate_forgetting_protocol(changed)

    def test_rehashed_unknown_protocol_fields_are_rejected(self):
        changed = dict(self.protocol)
        changed["unreviewed_policy"] = True
        changed.pop("protocol_sha256")
        changed["protocol_sha256"] = canonical_sha256(changed)
        with self.assertRaisesRegex(ValueError, "fields do not match"):
            validate_forgetting_protocol(changed)

    def test_rehashed_malformed_task_spec_is_rejected(self):
        changed = dict(self.protocol)
        changed["tasks"] = dict(changed["tasks"])
        changed["tasks"]["new_domain"] = {"role": "new", "weight": 1.0, "minimum_score": 0.9}
        changed.pop("protocol_sha256")
        changed["protocol_sha256"] = canonical_sha256(changed)
        with self.assertRaisesRegex(ValueError, "invalid forgetting protocol structure"):
            validate_forgetting_protocol(changed)

    def test_minimum_score_is_restricted_to_retained_tasks(self):
        with self.assertRaisesRegex(ValueError, "only valid for retained"):
            build_forgetting_protocol(
                "b" * 64,
                {
                    "retained": {"role": "retained", "weight": 1.0},
                    "new": {"role": "new", "weight": 1.0, "minimum_score": 0.5},
                },
                penalty_lambda=1.0,
            )

    def test_score_task_set_must_match_frozen_protocol(self):
        with self.assertRaisesRegex(ValueError, "exactly match"):
            evaluate_forgetting_sentinels(
                self.protocol, parent_scores=self.parent,
                no_train_scores=self.control,
                candidate_scores={"old_reasoning": 0.8},
            )

    def test_boolean_and_non_finite_scores_are_rejected(self):
        bad = dict(self.control)
        bad["new_domain"] = True
        with self.assertRaisesRegex(TypeError, "finite number"):
            evaluate_forgetting_sentinels(
                self.protocol, parent_scores=self.parent,
                no_train_scores=self.control, candidate_scores=bad,
            )


if __name__ == "__main__":
    unittest.main()
