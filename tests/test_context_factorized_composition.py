import unittest

import torch

from scripts.context_heldout_composition_experiment import (
    HELDOUT_BY_SEED, TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID,
)
from scripts.context_factorized_composition_experiment import (
    acceptance_exit_code, build_experiment_model, factorized_record_targets, train_seed,
)


class FactorizedContextSupervisionTests(unittest.TestCase):
    def test_cli_exit_code_fails_closed_on_scientific_gate_failure(self):
        self.assertEqual(acceptance_exit_code({"failed_acceptance_gates": []}), 0)
        self.assertEqual(
            acceptance_exit_code({"failed_acceptance_gates": ["heldout_joint_min_at_least_threshold"]}),
            1,
        )
        with self.assertRaises(ValueError):
            acceptance_exit_code({"acceptance_gates": {"all_pass": False}})

    def test_factor_targets_are_keyed_by_type_not_record_position(self):
        ids = torch.tensor([[41, 40], [40, 41]], dtype=torch.long)
        types = torch.tensor([
            [EVIDENCE_RECORD_CHANNEL_ID, TASK_RECORD_CHANNEL_ID],
            [TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID],
        ], dtype=torch.long)
        task_pos, evidence_pos, task_values, evidence_values = factorized_record_targets(ids, types)
        self.assertEqual(task_pos.tolist(), [1, 0])
        self.assertEqual(evidence_pos.tolist(), [0, 1])
        self.assertEqual(task_values.tolist(), [0, 0])
        self.assertEqual(evidence_values.tolist(), [1, 1])

    def test_factor_targets_reject_missing_or_duplicate_record_types(self):
        ids = torch.tensor([[40, 41]], dtype=torch.long)
        with self.assertRaises(ValueError):
            factorized_record_targets(ids, torch.tensor([[TASK_RECORD_CHANNEL_ID, TASK_RECORD_CHANNEL_ID]]))
        with self.assertRaises(ValueError):
            factorized_record_targets(ids, torch.tensor([[TASK_RECORD_CHANNEL_ID, 5]]))

    def test_factorized_head_receives_gradient_and_updates(self):
        seed = 1729
        model = build_experiment_model(seed)
        initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
        del model
        trained, diagnostics = train_seed(
            seed, HELDOUT_BY_SEED[0], steps=3, auxiliary_weight=0.5,
            initial_state_dict=initial,
        )
        self.assertTrue(diagnostics["factorized_head_gradient_nonzero"])
        self.assertTrue(diagnostics["factorized_head_parameters_changed"])
        self.assertTrue(diagnostics["parameters_changed"])
        self.assertEqual(diagnostics["steps"], 3)
        self.assertEqual(
            set(diagnostics["last_step_losses"]),
            {"language", "factor", "consistency", "total"},
        )
        self.assertFalse(trained.config.enable_lcsi_role_output_readout)

    def test_control_and_treatment_share_initialization_batches_and_optimizer(self):
        seed = 1729
        template = build_experiment_model(seed)
        state = {name: value.detach().clone() for name, value in template.state_dict().items()}
        del template
        _, control = train_seed(
            seed, HELDOUT_BY_SEED[0], steps=3, auxiliary_weight=0.0,
            initial_state_dict=state,
        )
        _, treatment = train_seed(
            seed, HELDOUT_BY_SEED[0], steps=3, auxiliary_weight=0.5,
            initial_state_dict=state,
        )
        self.assertEqual(
            control["initial_parameter_fingerprint"],
            treatment["initial_parameter_fingerprint"],
        )
        self.assertEqual(
            control["training_batch_schedule_sha256"],
            treatment["training_batch_schedule_sha256"],
        )
        self.assertEqual(
            control["optimizer_initial_state_sha256"],
            treatment["optimizer_initial_state_sha256"],
        )
        self.assertFalse(control["factorized_head_gradient_nonzero"])
        self.assertTrue(treatment["factorized_head_gradient_nonzero"])


if __name__ == "__main__":
    unittest.main()
