import unittest

from scripts.context_multihop_variable_binding_experiment import SEEDS
from scripts.context_iterative_kv_variable_binding import make_schedule
from scripts.context_lcsi_scheduled_rollout import (
    _classify_constant_termination, _target_for_address, teacher_forcing_probability, train_rollout_arm,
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

    def test_constant_termination_requires_the_correct_target_at_expected_depth(self):
        self.assertEqual(_classify_constant_termination(33, 33, 3, 3), "correct")
        self.assertEqual(_classify_constant_termination(34, 33, 3, 3), "incorrect")
        self.assertEqual(_classify_constant_termination(33, 33, 2, 3), "early")
        self.assertEqual(_classify_constant_termination(33, 12, 3, 3), "incorrect")

    def test_record_lookup_resolves_only_the_current_address(self):
        program = {
            "records": [(10, 6, 11), (11, 6, 31), (12, 6, 30)],
        }
        self.assertEqual(_target_for_address(program, 10), 11)
        self.assertEqual(_target_for_address(program, 11), 31)
        self.assertIsNone(_target_for_address(program, 99))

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
        coverage = evidence["rollout_coverage"]
        self.assertGreater(coverage["examples"], 0)
        self.assertGreater(coverage["supervised_hops"], 0)
        self.assertGreaterEqual(coverage["predicted_invalid_addresses"], 0)
        self.assertGreaterEqual(coverage["constant_terminations"], 0)
        self.assertGreaterEqual(coverage["cycle_terminations"], 0)
        self.assertGreaterEqual(coverage["max_hop_exhaustions"], 0)
        self.assertGreaterEqual(coverage["invalid_address_rate"], 0.0)
        self.assertLessEqual(coverage["invalid_address_rate"], 1.0)
        self.assertEqual(
            coverage["teacher_forced_transitions"] + coverage["self_conditioned_transitions"],
            coverage["rollout_transitions"],
        )
        self.assertEqual(
            sum(row["examples"] for row in coverage["by_depth"].values()),
            coverage["examples"],
        )
        self.assertEqual(
            coverage["completed_at_expected_depth"]
            + coverage["early_constant_terminations"]
            + coverage["incorrect_constant_terminations"],
            coverage["constant_terminations"],
        )
        for row in coverage["by_depth"].values():
            self.assertGreaterEqual(row["completion_rate"], 0.0)
            self.assertLessEqual(row["completion_rate"], 1.0)
        self.assertTrue(model.training is False)
        self.assertTrue(reader.training is False)


    def test_rollout_projects_hidden_state_to_vocab_for_high_token_id(self):
        # The reader hidden width is 32 while token ID 33 is a valid target.
        # This catches cross-entropy being applied directly to hidden states.
        program = {
            "query_variable": 10,
            "records": [(10, 6, 33)],
            "depth": 1,
            "target": 33,
        }
        (model, reader), evidence = train_rollout_arm(SEEDS[0], [[program]])
        self.assertGreater(evidence["changed_model_parameter_count"], 0)
        self.assertGreater(evidence["changed_reader_parameter_count"], 0)
        self.assertEqual(evidence["teacher_forcing_probability_first"], 0.0)
        self.assertEqual(evidence["teacher_forcing_probability_last"], 0.0)
        self.assertTrue(model.training is False)
        self.assertTrue(reader.training is False)


if __name__ == "__main__":
    unittest.main()
