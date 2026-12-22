import unittest

from scripts.audit_delayed_rollback_policy import EXPECTED_SEEDS, audit


def fixture():
    rows = []
    for i, sid in enumerate(EXPECTED_SEEDS):
        rows.append({
            "seed": sid,
            "delayed_rollback": {
                "observed_update_255_validation_loss_delta": 0.1 if i % 2 == 0 else -0.1
            },
            "final_loss_delta_rollback_minus_keep": -0.02 if i % 2 == 0 else 0.03,
            "final_accuracy_delta_rollback_minus_keep": 0.01 if i % 2 == 0 else -0.01,
        })
    return {"seeds": rows}


class IndependentRollbackAuditTests(unittest.TestCase):
    def test_exact_seed_batch_and_selective_policy(self):
        result = audit(fixture(), resamples=1000, seed=7)
        self.assertEqual(result["seed_count"], 16)
        self.assertEqual(result["triggered_seed_count"], 8)
        self.assertAlmostEqual(result["selective_minus_always_keep_mean_final_loss"], -0.01)
        self.assertAlmostEqual(result["selective_minus_always_keep_mean_final_accuracy"], 0.005)
        self.assertEqual(len(result["selective_loss_delta_bootstrap_95_ci"]), 2)

    def test_duplicate_seed_rejected(self):
        payload = fixture()
        payload["seeds"].append(payload["seeds"][0])
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            audit(payload, resamples=1000)

    def test_missing_or_unexpected_seed_rejected(self):
        payload = fixture()
        payload["seeds"].pop()
        with self.assertRaisesRegex(ValueError, "expected exactly seeds"):
            audit(payload, resamples=1000)

    def test_non_finite_metric_rejected(self):
        payload = fixture()
        payload["seeds"][0]["final_loss_delta_rollback_minus_keep"] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            audit(payload, resamples=1000)

    def test_small_bootstrap_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least 1000"):
            audit(fixture(), resamples=999)


if __name__ == "__main__":
    unittest.main()
