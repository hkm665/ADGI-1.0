import unittest

from scripts.context_44_symbol_lcsi_repeatability import _signatures, run_repeatability


class LCSIRepeatabilityTests(unittest.TestCase):
    def _fake_result(self):
        return {
            "per_seed": [{
                "seed": 210011,
                "arms": [{
                    "encoder_mode": "shared_transformer_record_encoder",
                    "training": {
                        "initial_model_sha256": "initial-model",
                        "initial_reader_sha256": "initial-reader",
                        "final_model_sha256": "final-model",
                        "final_reader_sha256": "final-reader",
                        "schedule_step_sha256": ["step-1", "step-2"],
                        "per_step_train_only_audit_sha256": ["audit-1", "audit-2"],
                        "loss_first_20": 1.0,
                        "loss_last_20": 0.1,
                    },
                    "heldout": {"rows": [{"key": [0, 4, 0], "correct": True}]},
                    "seen": {"rows": [{"key": [0, 0, 0], "correct": True}]},
                    "integrity_gates": {"candidate_row_permutation_invariant": True},
                    "performance_metrics": {"heldout_address_accuracy_36_of_36": True},
                }],
            }],
        }

    def test_signature_includes_final_weights_and_prediction_rows(self):
        first = _signatures(self._fake_result())
        second = _signatures(self._fake_result())
        key = "210011:shared_transformer_record_encoder"
        self.assertEqual(first[key]["signature_sha256"], second[key]["signature_sha256"])

        changed = self._fake_result()
        changed["per_seed"][0]["arms"][0]["training"]["final_model_sha256"] = "different"
        third = _signatures(changed)
        self.assertNotEqual(first[key]["signature_sha256"], third[key]["signature_sha256"])

    def test_repeatability_requires_at_least_two_runs(self):
        with self.assertRaises(ValueError):
            run_repeatability(steps=1, repeats=1)


if __name__ == "__main__":
    unittest.main()
