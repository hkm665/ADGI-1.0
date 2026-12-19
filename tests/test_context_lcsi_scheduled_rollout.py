import unittest

from scripts.context_multihop_variable_binding_experiment import SEEDS
from scripts.context_iterative_kv_variable_binding import (
    _query_hidden, build_pair, make_schedule,
)
from scripts.context_lcsi_scheduled_rollout import _address_hidden, _variant
from scripts.context_lcsi_scheduled_rollout import (
    _target_for_address, teacher_forcing_probability, train_rollout_arm,
)


class LCSIScheduledRolloutTests(unittest.TestCase):
    def test_teacher_forcing_schedule_decays_to_zero(self):
        self.assertEqual(teacher_forcing_probability(0, 5), 0.5)
        self.assertEqual(teacher_forcing_probability(4, 5), 0.0)
        self.assertEqual(teacher_forcing_probability(0, 1), 0.0)

    def test_teacher_forcing_schedule_rejects_invalid_indices(self):
        with self.assertRaises(ValueError):
            teacher_forcing_probability(-1, 5)
        with self.assertRaises(ValueError):
            teacher_forcing_probability(5, 5)
        with self.assertRaises(ValueError):
            teacher_forcing_probability(0, 0)

    def test_record_lookup_resolves_only_the_current_address(self):
        program = {
            "records": [(10, 6, 11), (11, 6, 31), (12, 6, 30)],
        }
        self.assertEqual(_target_for_address(program, 10), 11)
        self.assertEqual(_target_for_address(program, 11), 31)
        self.assertIsNone(_target_for_address(program, 99))

    def test_renaming_variant_transforms_oracle_path_for_trace_scoring(self):
        program = {
            "query_variable": 10, "path": [10, 11, 12], "target": 30,
            "records": [(10, 6, 11), (11, 6, 12), (12, 6, 30)],
            "depth": 3,
        }
        renamed = _variant(program, "renaming")
        self.assertNotEqual(renamed["query_variable"], program["query_variable"])
        self.assertEqual(len(renamed["path"]), len(program["path"]))
        self.assertEqual(renamed["path"][0], renamed["query_variable"])
        for current, following in zip(renamed["path"], renamed["path"][1:]):
            self.assertTrue(any(
                lhs == current and rhs == following
                for lhs, _op, rhs in renamed["records"]
            ))
        self.assertTrue(any(
            lhs == renamed["path"][-1] and rhs == renamed["target"]
            for lhs, _op, rhs in renamed["records"]
        ))
        self.assertEqual(program["path"], [10, 11, 12])

    def test_rollout_lhs_and_query_use_identical_contextual_address_encoder(self):
        import torch
        (model, _reader), _ = build_pair(SEEDS[0])
        lhs_ids = torch.tensor([[10, 11, 12]], dtype=torch.long)
        lhs = _address_hidden(model, lhs_ids)
        query = _query_hidden(model, lhs_ids)
        self.assertTrue(torch.equal(lhs, query))

    def test_rollout_training_does_not_require_oracle_path_or_vocab_projection(self):
        # Force the highest constant token ID (33). The reader's d_model is
        # 32, so this catches accidental CE over the raw hidden vector instead
        # of the model's vocabulary-projected logits.
        stripped = [[{
            "query_variable": 10,
            "records": [(10, 6, 33)],
            "target": 33,
            "depth": 1,
        }]]
        (model, reader), evidence = train_rollout_arm(SEEDS[0], stripped)
        self.assertGreater(evidence["changed_model_parameter_count"], 0)
        self.assertGreater(evidence["changed_reader_parameter_count"], 0)
        self.assertFalse(evidence["oracle_path_read_by_training_loop"])
        self.assertEqual(evidence["teacher_forcing_probability_first"], 0.0)
        self.assertEqual(evidence["teacher_forcing_probability_last"], 0.0)
        self.assertTrue(model.training is False)
        self.assertTrue(reader.training is False)


if __name__ == "__main__":
    unittest.main()
