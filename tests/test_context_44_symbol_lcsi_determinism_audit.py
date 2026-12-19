import unittest

from scripts.context_44_symbol_lcsi_determinism_audit import _repeat_signature


class LCSIDeterminismAuditTests(unittest.TestCase):
    def _row(self):
        return {
            "initial_model_sha256": "initial-model",
            "initial_reader_sha256": "initial-reader",
            "schedule_step_sha256": "schedule",
            "final_model_sha256": "final-model",
            "final_reader_sha256": "final-reader",
            "loss_first_20": 1.25,
            "loss_last_20": 0.125,
            "heldout": {
                "address_score_matrix_sha256": "scores",
                "address_top1_accuracy": 1.0,
                "positive_global_margin_count": 36,
                "minimum_global_margin": 0.1,
                "positive_same_lhs_margin_count": 36,
                "minimum_same_lhs_slot_margin": 0.2,
            },
        }

    def test_identical_repeat_signature_is_equal(self):
        self.assertEqual(_repeat_signature(self._row()), _repeat_signature(self._row()))

    def test_margin_change_is_not_hidden_by_equal_accuracy(self):
        left = self._row()
        right = self._row()
        right["heldout"]["minimum_global_margin"] = 0.099
        self.assertNotEqual(_repeat_signature(left), _repeat_signature(right))

    def test_final_weight_change_is_detected(self):
        left = self._row()
        right = self._row()
        right["final_model_sha256"] = "different"
        self.assertNotEqual(_repeat_signature(left), _repeat_signature(right))


if __name__ == "__main__":
    unittest.main()
